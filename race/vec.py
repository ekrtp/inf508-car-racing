"""Vectorized RaceEnv: a few worker processes with several environments each, results in shared memory. Windows-safe (spawn).

Environments restart by themselves. After step(): `feat` and `img` belong to the state the next action is for, `first` marks a fresh episode.
"""
import multiprocessing as mp
import os
from multiprocessing import shared_memory

import numpy as np


def gray(obs: np.ndarray) -> np.ndarray:
    """uint8 RGB -> uint8 gray; the submitted agents of the second round use the same function."""
    return ((obs[..., 0] * 77.0 + obs[..., 1] * 150.0 + obs[..., 2] * 29.0) / 256.0).astype(np.uint8)


def _layout(n: int, nf: int, act: int, pixels: bool) -> dict:
    d = {"act": ((n, act), "f4"), "feat": ((n, nf), "f4"), "rew": ((n,), "f4"), "done": ((n,), "u1"), "lap": ((n,), "u1"), "frames": ((n,), "i4"),
         "tile_frac": ((n,), "f4"), "near": ((n,), "i4")}
    if pixels:
        d["img"] = ((n, 96, 96), "u1")
    return d


def _map(buf, layout: dict) -> dict:
    out, o = {}, 0
    for k, (shape, dt) in layout.items():
        out[k] = np.ndarray(shape, dt, buf, o)
        o += (out[k].nbytes + 63) // 64 * 64
    return out


def _size(layout: dict) -> int:
    return sum((int(np.prod(s)) * np.dtype(t).itemsize + 63) // 64 * 64 for s, t in layout.values())


def low_priority() -> None:
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype, k.SetPriorityClass.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_ulong]
        if not k.SetPriorityClass(k.GetCurrentProcess(), 0x4000):  # below normal
            print("could not lower the priority", flush=True)


def _worker(conn, name: str, layout: dict, lo: int, hi: int, seeds, rng_seed: int, kw: dict) -> None:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    low_priority()
    from race.env import RaceEnv
    shm = shared_memory.SharedMemory(name=name)
    m = _map(shm.buf, layout)
    clean = kw.pop("half_clean", False)  # even environments run without disturbances: their laps measure the policy
    envs = [RaceEnv(seeds, rng_seed=rng_seed + i, **kw) for i in range(lo, hi)]
    if clean:
        for i, e in zip(range(lo, hi), envs):
            if i % 2 == 0:
                e.disturb = 0.0

    def put(i: int, e) -> None:
        m["feat"][i], m["near"][i] = e.features(), e.near
        if "img" in m:
            m["img"][i] = gray(e.obs)

    for i, e in zip(range(lo, hi), envs):
        e.reset()
        put(i, e)
    conn.send(b"r")
    while True:
        msg = conn.recv()
        if msg is None:
            break
        if msg:  # new settings, e.g. {"miss_penalty": 20}
            for e in envs:
                e.__dict__.update(msg)
        for i, e in zip(range(lo, hi), envs):
            r, d, info = e.step(m["act"][i])
            m["rew"][i], m["done"][i], m["lap"][i], m["frames"][i], m["tile_frac"][i] = r, d, info["lap"], info["frames"], info["tile_frac"]
            if d:
                e.reset()
            put(i, e)
        conn.send(b"d")
    del m
    shm.close()


class Vec:
    def __init__(self, seeds, workers: int, per_worker: int, rng_seed: int = 0, act: int = 2, **kw):
        from race.env import N_FEAT
        self.n = workers * per_worker
        layout = _layout(self.n, N_FEAT, act, kw.get("pixels", False))
        self.shm = shared_memory.SharedMemory(create=True, size=_size(layout))
        self.m = _map(self.shm.buf, layout)
        ctx = mp.get_context("spawn")
        self.conns, self.procs, self.settings = [], [], {}
        for w in range(workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, self.shm.name, layout, w * per_worker, (w + 1) * per_worker, seeds, rng_seed, kw), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        for c in self.conns:
            c.recv()

    def set(self, **kw) -> None:
        self.settings = kw

    def send(self, act: np.ndarray) -> None:
        self.m["act"][:] = act
        for c in self.conns:
            c.send(self.settings)
        self.settings = {}

    def wait(self) -> dict:
        for c in self.conns:
            c.recv()
        return self.m

    def step(self, act: np.ndarray) -> dict:
        self.send(act)
        return self.wait()

    def close(self) -> None:
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(5)
        self.m = None
        self.shm.close()
        self.shm.unlink()
