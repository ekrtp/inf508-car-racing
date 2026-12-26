"""Imitation agent: a CNN that maps pixels to steering and one pedal axis.

Input: the 96x96x3 RGB observation only, converted to grayscale and stacked over the last 4 decisions. The agent decides on every second frame and
holds the action in between, as in training. The network learned from a privileged teacher policy (on-line DAgger, see train.py). The teacher is used
only to label training data; it is not loaded or called here. Runs on the CPU, deterministic.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MODEL_DIR = Path(__file__).resolve().parent
STACK, REPEAT = 4, 2
PEDAL_ZERO, MAX_BRAKE = 0.3, 0.8


def _gray(obs: np.ndarray) -> np.ndarray:
    return ((obs[..., 0] * 77.0 + obs[..., 1] * 150.0 + obs[..., 2] * 29.0) / 256.0).astype(np.uint8)


def _to_env_action(x: np.ndarray) -> np.ndarray:
    """Steering + one pedal axis (brake below PEDAL_ZERO, gas above it)."""
    p = float(x[1])
    return np.array([2.0 * float(x[0]) - 1.0, max(0.0, (p - PEDAL_ZERO) / (1 - PEDAL_ZERO)), MAX_BRAKE * max(0.0, (PEDAL_ZERO - p) / PEDAL_ZERO)],
                    dtype=np.float32)


class _Net(nn.Module):
    def __init__(self, w: int):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(STACK, 32 * w, 8, 4), nn.ReLU(), nn.Conv2d(32 * w, 64 * w, 4, 2), nn.ReLU(), nn.Conv2d(64 * w, 64 * w, 3, 1),
                                  nn.ReLU(), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(64 * w * 64, 512), nn.ReLU())
        self.head = nn.Linear(512, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.head(self.fc(self.conv(x))))


class Agent:
    action_repeat = REPEAT

    def __init__(self):
        torch.set_num_threads(1)
        c = torch.load(MODEL_DIR / "weights.pt", map_location="cpu")
        self.net = _Net(c["width"])
        self.net.load_state_dict({k: v for k, v in c["net"].items() if not k.startswith("aux.")})
        self.net.eval()
        self.reset(0)

    def reset(self, seed: int) -> None:
        self._stack = self._action = None
        self._t = 0

    def predict(self, observation: np.ndarray) -> np.ndarray:
        if self._t % REPEAT == 0:
            g = _gray(observation)[None]
            self._stack = np.repeat(g, STACK, 0) if self._stack is None else np.concatenate([self._stack[1:], g])
            with torch.no_grad():
                x = self.net(torch.from_numpy(self._stack[None]).float() / 255.0)[0].numpy()
            self._action = _to_env_action(np.clip(x, 0.0, 1.0))
        self._t += 1
        return self._action
