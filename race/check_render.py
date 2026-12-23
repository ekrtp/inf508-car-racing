"""Is race/render.py pixel-identical to gymnasium, also off the road and on finished laps? And how fast is it?

    python -m race.check_render
"""
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

from common.fast_render import FastRenderCarRacing
from expert.expert_controller import ExpertParams, PurePursuitExpert
from race.render import RaceRender

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    seeds = json.loads((ROOT / "common/seeds.json").read_text())["train"][:6]
    params = ExpertParams(**json.loads((ROOT / "expert/best_params.json").read_text())["params"])
    rng = np.random.default_rng(0)
    real, fast = gym.make("CarRacing-v3", continuous=True), RaceRender(continuous=True)
    n = bad = worst = 0
    for k, seed in enumerate(seeds):
        a, _ = real.reset(seed=seed)
        b, _ = fast.reset(seed=seed)
        ex = PurePursuitExpert(params)
        ex.reset(fast)
        for t in range(700):
            d = int(np.abs(a.astype(int) - b.astype(int)).max())
            n, bad, worst = n + 1, bad + (d > 0), max(worst, d)
            act = ex.act(fast)
            if k % 2 and t % 150 > 110:  # leave the road and spin
                act = np.array([rng.choice([-1, 1]), 1, 0], dtype=np.float32)
            a, ra, ta, _, _ = real.step(act)
            b, rb, tb, _, _ = fast.step(act)
            assert abs(ra - rb) < 1e-9 and ta == tb
            if ta:
                break
    print(f"{n} frames, {bad} differ, largest difference {worst}/255")
    for name, env in (("gymnasium", real.unwrapped), ("fast_render", FastRenderCarRacing(continuous=True)), ("race.render", fast)):
        env.reset(seed=seeds[0])
        ex.reset(env)
        for _ in range(60):
            env.step(ex.act(env))
        t0 = time.perf_counter()
        for _ in range(300):
            env.step(ex.act(env))
        print(f"{name}: {300 / (time.perf_counter() - t0):.0f} frames/s")


if __name__ == "__main__":
    main()
