"""PPO agent with a Beta policy.

Input: the 96x96x3 RGB observation only, converted to grayscale and stacked over the last 4 decisions. The network returns a Beta
distribution for steering and for one pedal axis; the agent acts with the mode of that distribution, so it is deterministic.
Runs on the CPU. weights.pt holds the actor; the critic is used in training only and is not loaded here.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MODEL_DIR = Path(__file__).resolve().parent
FRAME_STACK = 4
IMG_SIZE = 96
ACT_DIM = 2
PEDAL_ZERO = 0.3
MAX_BRAKE = 0.8


def _to_env_action(x: np.ndarray) -> np.ndarray:
    """Steering + one pedal axis (brake below PEDAL_ZERO, gas above it). Same as to_env_action() in the training code."""
    steer = 2.0 * x[0] - 1.0
    gas = np.clip((x[1] - PEDAL_ZERO) / (1.0 - PEDAL_ZERO), 0.0, 1.0)
    brake = MAX_BRAKE * np.clip((PEDAL_ZERO - x[1]) / PEDAL_ZERO, 0.0, 1.0)
    return np.array([steer, gas, brake], dtype=np.float32)


def _rgb_to_gray(frame: np.ndarray) -> np.ndarray:
    gray = frame[..., 0] * 0.299 + frame[..., 1] * 0.587 + frame[..., 2] * 0.114
    return (gray / 255.0).astype(np.float32)


class _BetaActor(nn.Module):
    """Same network as BetaActor in training/agents/agent_B_ppo/model.py, copied so that this file needs no other module."""

    def __init__(self, in_channels: int = FRAME_STACK):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, IMG_SIZE, IMG_SIZE)
            flat = self.trunk(dummy).flatten(1).shape[1]
        self.fc = nn.Sequential(nn.Linear(flat, 256), nn.ReLU(inplace=True))
        self.alpha_head = nn.Linear(256, ACT_DIM)
        self.beta_head = nn.Linear(256, ACT_DIM)
        self.softplus = nn.Softplus()

    def deterministic_action(self, x: torch.Tensor) -> torch.Tensor:
        z = self.fc(self.trunk(x).flatten(1))
        alpha = self.softplus(self.alpha_head(z)) + 1.0
        beta = self.softplus(self.beta_head(z)) + 1.0
        # Beta mode; 1e-6: both softplus outputs can underflow to 0, and the mode would be 0/0 = nan (validate.py rejects that)
        return ((alpha - 1.0 + 1e-6) / (alpha + beta - 2.0 + 2e-6)).clamp(0.0, 1.0)


class Agent:
    def __init__(self):
        torch.set_num_threads(1)
        self.model = _BetaActor()
        ckpt = torch.load(MODEL_DIR / "weights.pt", map_location="cpu")
        state_dict = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self._stack = None
        self.action_repeat = 1  # config.json holds the value used in training
        cfg_path = MODEL_DIR / "config.json"
        if cfg_path.exists():
            import json
            self.action_repeat = json.loads(cfg_path.read_text()).get("action_repeat", 1)
        self._cached_action = None
        self._t = 0

    def reset(self, seed: int) -> None:
        self._stack = None
        self._cached_action = None
        self._t = 0

    def predict(self, observation: np.ndarray) -> np.ndarray:
        # Decide on every `action_repeat`-th frame and hold the action in between, as in training.
        if self._t % self.action_repeat == 0 or self._cached_action is None:
            # the stack advances once per DECISION, as in training (frames are action_repeat steps apart)
            gray = _rgb_to_gray(observation)
            if self._stack is None:
                self._stack = np.repeat(gray[None, :, :], FRAME_STACK, axis=0)
            else:
                self._stack = np.concatenate([self._stack[1:], gray[None, :, :]], axis=0)
            with torch.no_grad():
                x = torch.from_numpy(self._stack[None]).float()
                a = self.model.deterministic_action(x)[0].numpy()
            self._cached_action = _to_env_action(a)
        self._t += 1
        return self._cached_action
