"""CNN of the imitation agent.

Input: the last FRAME_STACK grayscale frames, values in [0, 1]. The stack lets the network sense motion; the indicator bar at the
bottom of the image is kept. Output: steering in [-1, 1] (tanh), gas and brake in [0, 1] (sigmoid).
"""
import numpy as np
import torch
import torch.nn as nn

FRAME_STACK = 4
IMG_SIZE = 96


def rgb_to_gray(frame: np.ndarray) -> np.ndarray:
    """frame: (H, W, 3) uint8 -> (H, W) float32 in [0, 1]."""
    # ITU-R BT.601 luma weights, cheap and standard for this kind of agent.
    gray = frame[..., 0] * 0.299 + frame[..., 1] * 0.587 + frame[..., 2] * 0.114
    return (gray / 255.0).astype(np.float32)


class FrameStacker:
    """Rolling stack of the last k grayscale frames."""

    def __init__(self, k: int = FRAME_STACK, size: int = IMG_SIZE):
        self.k = k
        self.size = size
        self.buf = None

    def reset(self):
        self.buf = None

    def push(self, frame_uint8: np.ndarray) -> np.ndarray:
        gray = rgb_to_gray(frame_uint8)
        if self.buf is None:
            self.buf = np.repeat(gray[None, :, :], self.k, axis=0)
        else:
            self.buf = np.concatenate([self.buf[1:], gray[None, :, :]], axis=0)
        return self.buf


class SmallCNN(nn.Module):
    def __init__(self, in_channels: int = FRAME_STACK):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=8, stride=4),  # 96 -> 23
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),  # 23 -> 10
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),  # 10 -> 8
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, IMG_SIZE, IMG_SIZE)
            flat_dim = self.features(dummy).flatten(1).shape[1]
        self.fc = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Linear(256, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        z = z.flatten(1)
        z = self.fc(z)
        out = self.head(z)
        steer = torch.tanh(out[:, 0:1])
        gas = torch.sigmoid(out[:, 1:2])
        brake = torch.sigmoid(out[:, 2:3])
        return torch.cat([steer, gas, brake], dim=1)
