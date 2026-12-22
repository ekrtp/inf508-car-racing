"""Task 1 report, part 2: expert lap completion on 200 FRESH train seeds
(no artificial perturbation -- just natural driving), with and without
recovery mode, to see how much recovery helps on genuinely-occurring hard
corners/slides (not just the artificially-induced excursions in
test_recovery.py). Uses the real reward/lap criterion (info["lap_finished"],
which already requires every tile, confirmed separately).

"Before" = recovery mode effectively disabled (thresholds set unreachable,
same code path as the tuned recovery-enabled expert, so this is a true
apples-to-apples comparison of the identical controller with recovery
switched off vs on, not two different code versions).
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


def run_seeds(params, seeds, max_steps=1000):
    env = FastCarRacing(render_mode=None, continuous=True, domain_randomize=False)
    expert = PurePursuitExpert(params)
    rewards, laps, frames = [], [], []
    for seed in seeds:
        obs, info = env.reset(seed=seed)
        expert.reset(env)
        total = 0.0
        step = 0
        for step in range(1, max_steps + 1):
            a = expert.act(env)
            obs, r, term, trunc, info = env.step(a, render=False)
            total += r
            if term or trunc:
                break
        rewards.append(total)
        laps.append(bool(info.get("lap_finished", False)))
        frames.append(step)
    env.close()
    return np.array(rewards), np.array(laps), np.array(frames)


def main():
    seed_data = json.loads((ROOT / "common" / "seeds.json").read_text())
    seeds = seed_data["train"][1700:1900]
    assert len(seeds) == 200

    best = json.loads((ROOT / "expert" / "best_params.json").read_text())
    base = dict(best["params"])

    no_recovery = dict(base)
    no_recovery.update(recovery_grass_wheels=5, recovery_heading_err=999.0,
                        recovery_slip_angle=999.0, recovery_lost_dist=1e9)

    t0 = time.perf_counter()
    r_before, laps_before, frames_before = run_seeds(ExpertParams(**no_recovery), seeds)
    t1 = time.perf_counter()
    r_after, laps_after, frames_after = run_seeds(ExpertParams(**base), seeds)
    t2 = time.perf_counter()

    cf_before = frames_before[laps_before]
    cf_after = frames_after[laps_after]
    print(f"BEFORE (recovery off): laps={laps_before.mean()*100:.1f}% ({laps_before.sum()}/200) "
          f"reward={r_before.mean():.1f}+-{r_before.std():.1f} "
          f"mean_frames_completed={cf_before.mean() if len(cf_before) else float('nan'):.1f} "
          f"[{t1-t0:.1f}s]")
    print(f"AFTER  (recovery on):  laps={laps_after.mean()*100:.1f}% ({laps_after.sum()}/200) "
          f"reward={r_after.mean():.1f}+-{r_after.std():.1f} "
          f"mean_frames_completed={cf_after.mean() if len(cf_after) else float('nan'):.1f} "
          f"[{t2-t1:.1f}s]")

    # McNemar-style paired breakdown
    fixed = [s for s, b, a in zip(seeds, laps_before, laps_after) if (not b) and a]
    broken = [s for s, b, a in zip(seeds, laps_before, laps_after) if b and (not a)]
    print(f"fixed by recovery (failed before, pass after): {len(fixed)} seeds: {fixed}")
    print(f"broken by recovery (passed before, fail after): {len(broken)} seeds: {broken}")

    out = dict(
        seeds=seeds,
        before=dict(laps_pct=float(laps_before.mean()*100), n_laps=int(laps_before.sum()),
                    reward_mean=float(r_before.mean()), reward_std=float(r_before.std()),
                    mean_frames_completed=float(cf_before.mean()) if len(cf_before) else None),
        after=dict(laps_pct=float(laps_after.mean()*100), n_laps=int(laps_after.sum()),
                   reward_mean=float(r_after.mean()), reward_std=float(r_after.std()),
                   mean_frames_completed=float(cf_after.mean()) if len(cf_after) else None),
        fixed_seeds=fixed, broken_seeds=broken,
    )
    (ROOT / "results" / "recovery_200seed_before_after.json").write_text(json.dumps(out, indent=2))
    print("wrote results/recovery_200seed_before_after.json")


if __name__ == "__main__":
    main()
