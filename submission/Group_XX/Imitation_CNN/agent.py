"""Placeholder submission agent: a hand-written pixel heuristic (no learning).
Keeps the submission folder valid while the real model (imitation-learned CNN)
is being trained. Self-contained: only numpy, no relative imports outside this
folder, per student_files/README.md.

Logic: look at a horizontal strip of the 96x96x3 observation ahead of the car,
classify pixels as "not grass" (road or curb) using the green-channel excess
test, take the centroid x-offset of that mask as a steering error, and apply a
small proportional controller. Gas is throttled down when steering hard to
reduce wheel-spin in turns. No brake except on very sharp corrections.

STATUS (see STATE.md): Agent A's real CNN is training now
(runs/agent_A_bc/bc_v1/). Swap this file for
agents/agent_A_imitation/agent_template.py + a copied weights.pt once that
training (and ideally a DAgger round) is done and evaluates better than this
heuristic on selection seeds.
"""
from pathlib import Path
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent


class Agent:
    def __init__(self):
        self.kp = 0.9
        self.base_gas = 0.35
        self._rng = np.random.default_rng(0)

    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        self._t = 0

    def predict(self, observation: np.ndarray) -> np.ndarray:
        self._t += 1
        img = observation.astype(np.int16)
        # forward-looking strip, excludes the car sprite and the bottom HUD bar
        strip = img[40:60, :, :]
        r, g, b = strip[..., 0], strip[..., 1], strip[..., 2]
        grass = (g - r > 20) & (g - b > 20)
        not_grass = ~grass
        cols = np.arange(strip.shape[1])
        if not_grass.any():
            weights = not_grass.sum(axis=0).astype(np.float64)
            centroid = float((weights * cols).sum() / max(weights.sum(), 1e-6))
        else:
            centroid = 48.0
        error = (centroid - 48.0) / 48.0
        steer = float(np.clip(self.kp * error, -1.0, 1.0))
        gas = float(np.clip(self.base_gas * (1.0 - 0.6 * abs(steer)), 0.0, 1.0))
        brake = 0.0
        if self._t < 15:
            # zoom-in animation: drive straight and gentle until the view settles
            steer, gas = 0.0, 0.2
        return np.array([steer, gas, brake], dtype=np.float32)
