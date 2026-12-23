"""PPO actor-critic for Agent B: Beta-distribution policy (bounded actions,
reported stronger than Gaussian for CarRacing-like continuous control per
arXiv 2111.02202), asymmetric critic (sees privileged state + pixels during
TRAINING only).

Action convention: internally we sample x in [0,1]^3 from
Beta(alpha_i, beta_i) per-dimension (never a raw Gaussian clipped/squashed --
Beta is naturally bounded on [0,1], no tanh-squash log-prob correction
needed). Log-probs stay in this [0,1] "x-space"; to_env_action() maps x to the
env's action only when calling env.step(). x has TWO dimensions: steering and
one pedal axis (brake below PEDAL_ZERO, gas above it). With separate gas and
brake dimensions an untrained policy holds both at ~0.5, the brake wins and the
car crawls (mean speed 4 vs 19 with one axis), so it never sees any reward.

Architecture mirrors Agent A's SmallCNN deliberately where it's a neutral
choice (frame-stack size, conv stem) just to have one less confound when
comparing them, but everything else is different: actor outputs a
distribution not a point estimate, there's a separate critic with privileged
inputs, and training is PPO (on-policy, GAE, clipped surrogate) not
behavior cloning. No weight sharing and no warm start from Agent A's
checkpoint -- the owner's explicit instruction, to keep the "two different
algorithms" comparison honest.
"""
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Beta

FRAME_STACK = 4
IMG_SIZE = 96
ACT_DIM = 2
PEDAL_ZERO = 0.3
MAX_BRAKE = 0.8  # >= 0.9 locks the wheels in car_dynamics.py


def to_env_action(x: np.ndarray) -> np.ndarray:
    """(..., 2) in [0,1] -> (..., 3) env action. agent_template.py has a copy: keep both identical."""
    steer = 2.0 * x[..., 0] - 1.0
    gas = np.clip((x[..., 1] - PEDAL_ZERO) / (1.0 - PEDAL_ZERO), 0.0, 1.0)
    brake = MAX_BRAKE * np.clip((PEDAL_ZERO - x[..., 1]) / PEDAL_ZERO, 0.0, 1.0)
    return np.stack([steer, gas, brake], axis=-1).astype(np.float32)


def _cnn_trunk(in_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(inplace=True),
    )


def _flat_dim(trunk: nn.Module, in_channels: int) -> int:
    with torch.no_grad():
        dummy = torch.zeros(1, in_channels, IMG_SIZE, IMG_SIZE)
        return trunk(dummy).flatten(1).shape[1]


class BetaActor(nn.Module):
    """Pixels only -- this is what the submitted Agent.predict() runs."""

    def __init__(self, in_channels: int = FRAME_STACK):
        super().__init__()
        self.trunk = _cnn_trunk(in_channels)
        flat = _flat_dim(self.trunk, in_channels)
        self.fc = nn.Sequential(nn.Linear(flat, 256), nn.ReLU(inplace=True))
        self.alpha_head = nn.Linear(256, ACT_DIM)
        self.beta_head = nn.Linear(256, ACT_DIM)
        self.softplus = nn.Softplus()

    def dist_params(self, x: torch.Tensor):
        z = self.fc(self.trunk(x).flatten(1))
        alpha = self.softplus(self.alpha_head(z)) + 1.0
        beta = self.softplus(self.beta_head(z)) + 1.0
        return alpha, beta

    def forward(self, x: torch.Tensor) -> Beta:
        alpha, beta = self.dist_params(x)
        return Beta(alpha, beta)

    def deterministic_action(self, x: torch.Tensor) -> torch.Tensor:
        """Mode of Beta(alpha,beta) when alpha,beta>1: (alpha-1)/(alpha+beta-2).
        Used at inference (no sampling noise) for the submitted agent."""
        alpha, beta = self.dist_params(x)
        # 1e-6: both softplus outputs can underflow to 0, and the mode would be 0/0 = nan (validate.py rejects that)
        return ((alpha - 1.0 + 1e-6) / (alpha + beta - 2.0 + 2e-6)).clamp(0.0, 1.0)


class PrivilegedCritic(nn.Module):
    """Pixels + privileged env-internal features -- TRAINING ONLY. Never part
    of the submitted agent; this is the 'critic sees privileged state' choice
    the owner explicitly allowed as long as the actor stays pixels-only."""

    def __init__(self, in_channels: int = FRAME_STACK, priv_dim: int = 8):
        super().__init__()
        self.trunk = _cnn_trunk(in_channels)
        flat = _flat_dim(self.trunk, in_channels)
        self.fc = nn.Sequential(nn.Linear(flat + priv_dim, 256), nn.ReLU(inplace=True))
        self.value_head = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor, priv: torch.Tensor) -> torch.Tensor:
        z = self.trunk(x).flatten(1)
        z = torch.cat([z, priv], dim=1)
        z = self.fc(z)
        return self.value_head(z).squeeze(-1)
