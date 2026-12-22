"""Builds frame-stacked (X, y) training windows from expert_bc npz shards.

Each shard has flat arrays obs/act/seed/t where t resets to 0 at the start of
every episode. We group contiguous runs of the same seed and build a
FRAME_STACK window ending at each frame (left-padded with repeats of the
first frame, matching agents/agent_A_imitation/model.py's FrameStacker so
train/inference preprocessing matches exactly).
"""
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.utils.data import Dataset

from .model import FRAME_STACK, rgb_to_gray


def _episode_boundaries(seed_arr: np.ndarray, t_arr: np.ndarray):
    """Yield (start, end) index ranges, one per episode, using t resets to 0
    as the boundary signal (robust even if the same seed repeats across
    shards)."""
    starts = np.where(t_arr == 0)[0]
    ends = np.append(starts[1:], len(t_arr))
    return list(zip(starts, ends))


class BCDataset(Dataset):
    def __init__(self, shard_paths: List[Path], max_episodes: int | None = None):
        self.gray_frames = []  # list of per-episode (T,96,96) uint8 arrays (quantized
                                # grayscale, 4x smaller in RAM than float32; cast to
                                # float in __getitem__ -- with 233k+ frames across
                                # BC+DAgger shards this keeps memory well under the
                                # machine's "6 GB must stay free" budget)
        self.actions = []      # list of per-episode (T,3) float32 arrays
        self.index = []        # list of (episode_idx, frame_idx)

        n_eps = 0
        for path in shard_paths:
            d = np.load(path)
            obs, act, seed_arr, t_arr = d["obs"], d["act"], d["seed"], d["t"]
            for start, end in _episode_boundaries(seed_arr, t_arr):
                if max_episodes is not None and n_eps >= max_episodes:
                    break
                gray = np.stack([(rgb_to_gray(obs[i]) * 255).astype(np.uint8) for i in range(start, end)], axis=0)
                self.gray_frames.append(gray)
                self.actions.append(act[start:end].astype(np.float32))
                ep_idx = len(self.gray_frames) - 1
                for frame_idx in range(end - start):
                    self.index.append((ep_idx, frame_idx))
                n_eps += 1

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ep_idx, frame_idx = self.index[i]
        gray = self.gray_frames[ep_idx]
        lo = frame_idx - FRAME_STACK + 1
        if lo < 0:
            pad = np.repeat(gray[0:1], -lo, axis=0)
            stack = np.concatenate([pad, gray[0: frame_idx + 1]], axis=0)
        else:
            stack = gray[lo: frame_idx + 1]
        x = torch.from_numpy(stack.copy()).float() / 255.0
        y = torch.from_numpy(self.actions[ep_idx][frame_idx].copy())
        return x, y
