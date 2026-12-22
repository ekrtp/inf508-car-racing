"""Grid-sweeps the expert's recovery_target_speed (tuning range ~10-25 m/s,
per the owner) on a FRESH set of induced-excursion trials (train seeds
1600-1660, disjoint from the official 52-case report seeds 900-960 used in
expert/test_recovery.py, so tuning and reporting don't share cases).

Reuses the exact same corner-detection + burst-injection methodology as
test_recovery.py so the induced states are comparable, just on different
seeds to keep tuning and the final before/after report separate.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.fast_car_racing import FastCarRacing  # noqa: E402
from expert.expert_controller import PurePursuitExpert, ExpertParams  # noqa: E402


def run_trial(env, expert, seed, burst_len, post_burst_budget=900,
              corner_steer_threshold=0.8, min_ang_vel=1.0, min_speed=30.0, max_warmup_search=900):
    obs, info = env.reset(seed=seed)
    expert.reset(env)
    n_track = len(env.track)

    found_corner = False
    for step in range(1, max_warmup_search + 1):
        a = expert.act(env)
        speed = float(np.linalg.norm(env.car.hull.linearVelocity))
        ang_vel = abs(float(env.car.hull.angularVelocity))
        if abs(a[0]) >= corner_steer_threshold and ang_vel >= min_ang_vel and speed >= min_speed:
            found_corner = True
            break
        obs, r, term, trunc, info = env.step(a, render=False)
        if term or trunc:
            return None
    if not found_corner:
        return None

    burst_action = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    for _ in range(burst_len):
        obs, r, term, trunc, info = env.step(burst_action, render=False)
        if term or trunc:
            return dict(outcome="crashed_during_burst")

    grass_post_burst = sum(1 for w in env.car.wheels if len(w.tiles) == 0)
    if grass_post_burst < 2:
        return None

    lap_finished = False
    for _ in range(post_burst_budget):
        a = expert.act(env)
        obs, r, term, trunc, info = env.step(a, render=False)
        if info.get("lap_finished"):
            lap_finished = True
        if term or trunc:
            break

    return dict(outcome="lap_finished" if lap_finished else "lap_not_finished", grass_post_burst=grass_post_burst)


def main():
    seed_data = json.loads((ROOT / "common" / "seeds.json").read_text())
    trial_seeds = seed_data["train"][1600:1660]  # disjoint from the 900-960 report seeds

    best = json.loads((ROOT / "expert" / "best_params.json").read_text())
    base_params = dict(best["params"])

    env = FastCarRacing(render_mode=None, continuous=True, domain_randomize=False)

    t0 = time.perf_counter()
    sweep_results = {}
    for rec_speed in (10.0, 14.0, 18.0, 22.0, 25.0):
        p = dict(base_params)
        p["recovery_target_speed"] = rec_speed
        expert = PurePursuitExpert(ExpertParams(**p))
        n_valid, n_finished = 0, 0
        for seed in trial_seeds:
            for burst_len in (13, 15, 17, 18, 20, 25):
                res = run_trial(env, expert, seed, burst_len=burst_len)
                if res is None:
                    continue
                n_valid += 1
                if res["outcome"] == "lap_finished":
                    n_finished += 1
        pct = n_finished / max(n_valid, 1) * 100
        sweep_results[rec_speed] = dict(n_valid=n_valid, n_finished=n_finished, pct=pct)
        print(f"recovery_target_speed={rec_speed:.0f}: {n_finished}/{n_valid} ({pct:.0f}%) recovered to a finished lap")
    env.close()

    dt = time.perf_counter() - t0
    print(f"\nsweep done in {dt:.1f}s")
    best_speed = max(sweep_results, key=lambda k: sweep_results[k]["pct"])
    print(f"best recovery_target_speed: {best_speed}")

    out = ROOT / "results" / "recovery_speed_sweep.json"
    out.write_text(json.dumps(sweep_results, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
