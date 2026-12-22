"""Builds frame-stacked (X, y) training windows from expert_bc npz shards.

Each shard has flat arrays obs/act/seed/t where t resets to 0 at the start of
every episode. We group contiguous runs of the same seed and build a
FRAME_STACK window ending at each frame (left-padded with repeats of the
first frame, matching agents/agent_A_imitation/model.py's FrameStacker so
train/inference preprocessing matches exactly).

Session 4 performance fix: __getitem__ used to rebuild each window with a
fresh np.concatenate/np.repeat call (and rgb_to_gray was called once PER
FRAME in a Python loop at load time) -- both pure per-sample Python/numpy
overhead with no vectorization. Switched to (a) one vectorized rgb_to_gray
call per episode instead of per frame, and (b) precomputing all sliding
windows per episode ONCE via numpy's sliding_window_view (a zero-copy view,
not a real copy) so __getitem__ becomes a cheap slice. This is the "load
data faster rather than train less" fix -- torch DataLoader num_workers>0
was tried and made things WORSE on this machine: Windows uses spawn (not
fork) for multiprocessing, so each worker process gets its own full
pickled COPY of the dataset rather than sharing memory, which for a
dataset this size (hundreds of thousands of frames) costs several GB AND
several minutes PER WORKER just to reconstruct -- num_workers=0 with a
vectorized __getitem__ is the right fix here, not more worker processes.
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
            # stale_mask (session 4): frames whose LABEL came from the OLD
            # expert (no recovery mode) while off-road, flagged by
            # expert/flag_stale_labels.py from the stored pixels -- dropped
            # entirely rather than down-weighted (simpler to implement
            # correctly: no per-sample weight plumbing needed through the
            # DataLoader/loss, and these are a small minority of frames).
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
