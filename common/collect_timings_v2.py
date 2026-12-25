"""Write results/round2/timings.json and copy the learning curves of round 2 to results/round2/curves/, so the report needs only tracked files.

Only finished runs (EXIT line in runs/race/<run>.log) are listed. `used` marks the runs behind the submitted agents; the others are experiments.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RACE, OUT = ROOT / "runs/race", ROOT / "results/round2"
USED = {"t1": "teacher, stage 1", "s0.04": "teacher, stage 2", "t3": "teacher, stage 3", "d1": "distillation", "p4": "PPO from pixels"}


def main() -> None:
    (OUT / "curves").mkdir(parents=True, exist_ok=True)
    t = {}
    for log in sorted(RACE.glob("*/log.csv")):
        name, text = log.parent.name, RACE / f"{log.parent.name}.log"
        if not text.exists() or "\nEXIT" not in text.read_text(encoding="utf-8", errors="replace"):
            continue
        with open(log, encoding="utf-8") as f:
            r = list(csv.DictReader(f))
        if not r:
            continue
        key = next(iter(r[0]))  # after a restart from a checkpoint some updates appear twice: keep the later row
        r = sorted({int(x[key]): x for x in r}.values(), key=lambda x: int(x[key]))
        with open(OUT / "curves" / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(r[0]))
            w.writeheader()
            w.writerows(r)
        d = int(r[-1]["decisions"]) if "decisions" in r[-1] else int(r[-1]["frames"]) // 2
        t[name] = {"used": USED.get(name), "decisions": d, "wall_s": int(r[-1]["wall_s"])}
    (OUT / "timings.json").write_text(json.dumps(t, indent=2) + "\n")
    print(json.dumps(t, indent=1))


if __name__ == "__main__":
    main()
