"""Second-dimension sweep (recovery_gas) at the best recovery_target_speed
found by tune_recovery_speed.py, on the SAME tuning seeds (1600-1660,
disjoint from the official 52-case report seeds 900-960)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from common.fast_car_racing import FastCarRacing  # noqa: E402
from expert.expert_controller import PurePursuitExpert, ExpertParams  # noqa: E402
from expert.tune_recovery_speed import run_trial  # noqa: E402


def main():
    seed_data = json.loads((ROOT / "common" / "seeds.json").read_text())
    trial_seeds = seed_data["train"][1600:1660]

    best = json.loads((ROOT / "expert" / "best_params.json").read_text())
    base_params = dict(best["params"])
    base_params["recovery_target_speed"] = 25.0

    env = FastCarRacing(render_mode=None, continuous=True, domain_randomize=False)

    t0 = time.perf_counter()
    results = {}
    for gas in (0.25, 0.4, 0.55, 0.7):
        p = dict(base_params)
        p["recovery_gas"] = gas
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
        results[gas] = dict(n_valid=n_valid, n_finished=n_finished, pct=pct)
        print(f"recovery_gas={gas:.2f}: {n_finished}/{n_valid} ({pct:.0f}%) recovered")
    env.close()
    print(f"\ndone in {time.perf_counter()-t0:.1f}s")
    best_gas = max(results, key=lambda k: results[k]["pct"])
    print(f"best recovery_gas: {best_gas}")
    (ROOT / "results" / "recovery_gas_sweep.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
