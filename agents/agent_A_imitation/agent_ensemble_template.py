"""Template for submission/Group_XX/Imitation_CNN/agent.py -- copy this in
(with weights.pt) once Agent A's training/DAgger has produced a checkpoint
you're satisfied with; do NOT overwrite the placeholder heuristic there
before that, or the submission folder stops passing validate.py in the
meantime.

Agent A: imitation-learned CNN (behavior cloning from a privileged expert,
refined with DAgger). Self-contained: only numpy + torch (CPU), relative
paths from MODEL_DIR, no network/training/env access at inference.

The privileged expert used to GENERATE the training data (see
expert/expert_controller.py and EXPERIMENTS.md in the project root) is
NOT part of this folder and is never invoked at inference -- it was only
ever used offline to label pixel observations collected by driving the real
env, and later to relabel this student's own rollouts during DAgger. This
Agent only ever sees the 96x96x3 pixel observation and its own internal
frame-stack state, exactly like the interface requires.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

MODEL_DIR = Path(__file__).resolve().parent
FRAME_STACK = 4
IMG_SIZE = 96


def _rgb_to_gray(frame: np.ndarray) -> np.ndarray:
    gray = frame[..., 0] * 0.299 + frame[..., 1] * 0.587 + frame[..., 2] * 0.114
    return (gray / 255.0).astype(np.float32)


class _SmallCNN(nn.Module):
    """Must stay architecturally identical to agents/agent_A_imitation/model.py's
    SmallCNN (copied here so this folder is self-contained per the submission
    rules -- no imports reaching outside MODEL_DIR)."""

    def __init__(self, in_channels: int = FRAME_STACK):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1), nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, IMG_SIZE, IMG_SIZE)
            flat_dim = self.features(dummy).flatten(1).shape[1]
        self.fc = nn.Sequential(nn.Linear(flat_dim, 256), nn.ReLU(inplace=True))
        self.head = nn.Linear(256, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.fc(self.features(x).flatten(1))
        out = self.head(z)
        steer = torch.tanh(out[:, 0:1])
        gas = torch.sigmoid(out[:, 1:2])
        brake = torch.sigmoid(out[:, 2:3])
        return torch.cat([steer, gas, brake], dim=1)


class Agent:
    def __init__(self):
        torch.set_num_threads(1)  # keep inference light/predictable on CPU
        self.models = []  # ensemble: the action is the mean over several independently trained networks
        for state_dict in torch.load(MODEL_DIR / "weights.pt", map_location="cpu")["models"]:
            m = _SmallCNN()
            m.load_state_dict(state_dict)
            self.models.append(m.eval())
        self._stack = None

    def reset(self, seed: int) -> None:
        self._stack = None

    def predict(self, observation: np.ndarray) -> np.ndarray:
        gray = _rgb_to_gray(observation)
        if self._stack is None:
            self._stack = np.repeat(gray[None, :, :], FRAME_STACK, axis=0)
        else:
            self._stack = np.concatenate([self._stack[1:], gray[None, :, :]], axis=0)
        with torch.no_grad():
            x = torch.from_numpy(self._stack[None]).float()
            action = torch.stack([m(x)[0] for m in self.models]).mean(0).numpy()
        return action.astype(np.float32)
