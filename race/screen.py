"""Measure the last checkpoints of a run as submitted agents (agent.py on the CPU) and choose one.

    python -m race.screen --run d1 --kind imitation

1. final.pt and the last snapshots drive train[1800:2000]. The best one: 1 % more laps counts as much as 12 frames.
2. Only that one drives the 200 selection2 tracks. Finished CSV files are reused, so an interrupted call can be repeated.
Output: results/round2/screen_<run>_<checkpoint>.csv, <run>_selection2.csv, <run>_choice.json; agent folders in runs/race/<run>/agents/.
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch

from race.eval import ROOT, run, show

OUT = ROOT / "results/round2"
TEMPLATE = {"imitation": "agents/agent_A_imitation/agent_v2_template.py", "ppo": "agents/agent_B_ppo/agent_template.py",
            "ppo2": "agents/agent_B_ppo/agent_v2_template.py"}


def build(ckpt: Path, kind: str) -> Path:
    d = ckpt.parent / "agents" / ckpt.stem
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / TEMPLATE[kind], d / "agent.py")
    c = torch.load(ckpt, map_location="cpu")
    if kind == "imitation":
        torch.save({"net": {k: v for k, v in c["net"].items() if not k.startswith("aux.")}, "width": c.get("width", 1)}, d / "weights.pt")
    elif kind == "ppo2":
        torch.save({"net": {k: v for k, v in c["net"].items() if not k.startswith("aux.")}}, d / "weights.pt")
    else:
        torch.save(c["actor"], d / "weights.pt")
        (d / "config.json").write_text(json.dumps({"action_repeat": 2}))
    return d


def measure(agent: Path, tracks: list[int], out: Path, jobs: int) -> list[dict]:
    if not out.exists():
        r = run(agent, tracks, jobs)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r[0]))
            w.writeheader()
            w.writerows(r)
    with open(out) as f:
        return [{"frames": int(x["frames"]), "reward": float(x["reward"]), "tile_frac": float(x["tile_frac"]),
                 "lap_finished": x["lap_finished"] == "True"} for x in csv.DictReader(f)]


def score(r: list[dict]) -> float:
    f = [x["frames"] for x in r if x["lap_finished"]]
    return 100 * len(f) / len(r) - (np.mean(f) if f else 1000) / 12


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--kind", choices=list(TEMPLATE), required=True)
    ap.add_argument("--last", type=int, default=3, help="snapshots besides final.pt")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds, d = json.loads((ROOT / "common/seeds.json").read_text()), ROOT / "runs/race" / a.run
    cks = sorted(d.glob("snap_*.pt"))[-a.last:] + [p for p in (d / "final.pt",) if p.exists()]
    res = {}
    for c in cks:
        r = measure(build(c, a.kind), seeds["train"][1800:2000], OUT / f"screen_{a.run}_{c.stem}.csv", a.jobs)
        res[c.stem] = score(r)
        print(show(c.stem, r), flush=True)
    best = max(res, key=res.get)
    r = measure(d / "agents" / best, seeds["selection2"], OUT / f"{a.run}_selection2.csv", a.jobs)
    print("chosen", show(best + " on selection2", r), flush=True)
    (OUT / f"{a.run}_choice.json").write_text(json.dumps({"checkpoint": f"runs/race/{a.run}/{best}.pt", "scores": res}, indent=2))


if __name__ == "__main__":
    main()
