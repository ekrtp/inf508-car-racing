"""PPO actor-critic for Agent B: Beta-distribution policy (bounded actions,
reported stronger than Gaussian for CarRacing-like continuous control per
arXiv 2111.02202), asymmetric critic (sees privileged state + pixels during
TRAINING only).

Action convention: internally we sample x in [0,1]^3 from
Beta(alpha_i, beta_i) per-dimension (never a raw Gaussian clipped/squashed --
Beta is naturally bounded on [0,1], no tanh-squash log-prob correction
needed). x is mapped to the env's actual action space only when calling
env.step(): steer = 2*x[0]-1 (affine, constant Jacobian -- doesn't affect the
PPO ratio since the SAME transform applies to old and new policy, so we
keep log-probs in the un-transformed [0,1] "x-space" throughout rollout
storage and the PPO update), gas = x[1], brake = x[2].

Architecture mirrors Agent A's SmallCNN deliberately where it's a neutral
choice (frame-stack size, conv stem) just to have one less confound when
comparing them, but everything else is different: actor outputs a
distribution not a point estimate, there's a separate critic with privileged
inputs, and training is PPO (on-policy, GAE, clipped surrogate) not
behavior cloning. No weight sharing and no warm start from Agent A's
checkpoint -- the owner's explicit instruction, to keep the "two different
algorithms" comparison honest.
"""
import torch
import torch.nn as nn
from torch.distributions import Beta

FRAME_STACK = 4
IMG_SIZE = 96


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
        self.alpha_head = nn.Linear(256, 3)
        self.beta_head = nn.Linear(256, 3)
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
        return (alpha - 1.0) / (alpha + beta - 2.0)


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
