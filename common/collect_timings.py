"""Write results/timings.json and results/training_curves/ from the untracked logs in runs/ and data/, so the report needs only tracked files.

Collection times are wall time from the creation of the log to its last write; training times are the sums in metrics.csv.
"""
import csv
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS, DATA, CURVES = ROOT / "runs", ROOT / "data", ROOT / "results/training_curves"


def span(p: Path) -> float:
    s = p.stat()
    return round(s.st_mtime - s.st_birthtime, 1)


def rows(p: Path) -> list[dict]:
    with open(p, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if None not in r.values()]


def main() -> None:
    t = {"unit": "seconds", "expert_tuning_s": float(re.findall(r"elapsed=([\d.]+)s", (RUNS / "expert_tune/tune.log").read_text())[-1])}
    stats = [e for p in sorted((DATA / "expert_bc").glob("*.stats.json")) for e in json.loads(p.read_text())]
    logs = sorted((DATA / "expert_bc").glob("*.log"))
    t["collect"] = {"expert": {"wall_s": round(max(p.stat().st_mtime for p in logs) - min(p.stat().st_birthtime for p in logs), 1),
                               "episodes": len(stats), "frames": sum(e["frames"] for e in stats), "processes": 3}}
    for r in (1, 2, 3):
        log = RUNS / f"agent_A_bc/dagger_round{r}.log"
        frames, eps = re.search(r"(\d+) frames from (\d+) episodes", log.read_text()).groups()
        t["collect"][f"dagger{r}"] = {"wall_s": span(log), "episodes": int(eps), "frames": int(frames), "processes": 1}
    CURVES.mkdir(exist_ok=True)
    t["bc_train"] = {}
    for v in (1, 2, 3, 4):
        m = RUNS / f"agent_A_bc/bc_v{v}/metrics.csv"
        shutil.copy(m, CURVES / f"bc_v{v}.csv")
        q = rows(m)
        t["bc_train"][f"bc_v{v}"] = {"epochs": len(q), "wall_s": round(sum(float(r["epoch_seconds"]) for r in q), 1)}
    m = RUNS / "agent_B_ppo/ppo_v3/metrics.csv"
    shutil.copy(m, CURVES / "ppo_v3.csv")
    q = rows(m)
    s1 = rows(RUNS / "agent_B_ppo/ppo_v2/metrics.csv")[-1]
    t["ppo_train"] = {"stage1": {"decisions": int(s1["global_step"]), "wall_s": round(float(s1["wall_time_s"]), 1)},
                      "end": {"update": int(q[-1]["update"]), "decisions": int(q[-1]["global_step"]), "wall_s": round(float(q[-1]["wall_time_s"]), 1)}}
    (ROOT / "results/timings.json").write_text(json.dumps(t, indent=2))
    print(json.dumps(t, indent=2))


if __name__ == "__main__":
    main()
