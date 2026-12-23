"""Frame-stacked (observation, action) training windows from the .npz shards.

A shard has flat arrays obs/act/seed/t; t restarts at 0 with every episode. The window of a frame ends at that frame and is padded
on the left with the first frame, exactly as FrameStacker does at inference. All windows of an episode are one zero-copy
sliding_window_view, so __getitem__ is a slice. Use num_workers=0 on Windows: spawned workers each get a full copy of the data.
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


def _build_windows(gray: np.ndarray) -> np.ndarray:
    """gray: (T, 96, 96) uint8 -> (T, FRAME_STACK, 96, 96) uint8, window i
    ending at frame i (left-padded with repeats of frame 0). Built once via
    a zero-copy sliding_window_view over a small, explicitly-padded array --
    no per-sample concatenation at train time."""
    pad = np.repeat(gray[0:1], FRAME_STACK - 1, axis=0)
    padded = np.concatenate([pad, gray], axis=0)  # (T + FRAME_STACK - 1, 96, 96)
    # sliding_window_view appends the window axis at the end: (T, 96, 96, FRAME_STACK)
    windows = np.lib.stride_tricks.sliding_window_view(padded, FRAME_STACK, axis=0)
    return np.moveaxis(windows, -1, 1)  # -> (T, FRAME_STACK, 96, 96)


class BCDataset(Dataset):
    def __init__(self, shard_paths: List[Path], max_episodes: int | None = None):
        self.windows = []      # list of per-episode (T, FRAME_STACK, 96, 96) uint8 VIEWS
        self.actions = []      # list of per-episode (T,3) float32 arrays
        self.index = []        # list of (episode_idx, frame_idx)
        self.n_stale_dropped = 0

        n_eps = 0
        for path in shard_paths:
            d = np.load(path)
            obs, act, seed_arr, t_arr = d["obs"], d["act"], d["seed"], d["t"]
            # optional mask from expert/flag_stale_labels.py: off-road frames labeled by the expert without recovery mode
            stale_path = path.with_suffix("").with_suffix(".stale_mask.npy")
            stale_mask = np.load(stale_path) if stale_path.exists() else np.zeros(len(obs), dtype=bool)
            for start, end in _episode_boundaries(seed_arr, t_arr):
                if max_episodes is not None and n_eps >= max_episodes:
                    break
                gray = (rgb_to_gray(obs[start:end]) * 255).astype(np.uint8)  # vectorized, whole episode at once
                self.windows.append(_build_windows(gray))
                self.actions.append(act[start:end].astype(np.float32))
                ep_idx = len(self.windows) - 1
                for frame_idx in range(end - start):
                    if stale_mask[start + frame_idx]:
                        self.n_stale_dropped += 1
                        continue
                    self.index.append((ep_idx, frame_idx))
                n_eps += 1
        if self.n_stale_dropped:
            print(f"BCDataset: dropped {self.n_stale_dropped} stale (off-road, old-expert-labeled) frames")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        ep_idx, frame_idx = self.index[i]
        stack = self.windows[ep_idx][frame_idx]  # (FRAME_STACK, 96, 96) uint8, cheap slice of a precomputed view
        x = torch.from_numpy(stack.copy()).float() / 255.0
        y = torch.from_numpy(self.actions[ep_idx][frame_idx].copy())
        return x, y
