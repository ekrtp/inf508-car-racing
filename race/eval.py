"""Drive an agent folder over a seed set with the fast, pixel-identical renderer, in several processes. Screening and selection.

    python -m race.eval --agent runs/race/d1/agent --seeds train --start 1900 --out results/round2/x.csv --jobs 3

Numbers for the report still come from common/eval_harness.py (unmodified gymnasium).
"""
import argparse
import csv
import importlib.util
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load(folder: Path):
    spec = importlib.util.spec_from_file_location("a" + str(abs(hash(str(folder)))), folder / "agent.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.Agent()


def part(q) -> list[dict]:
    folder, tracks = q
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    from race.render import RaceRender
    from race.vec import low_priority
    low_priority()
    agent, env, out = load(Path(folder)), RaceRender(continuous=True), []
    rep = getattr(agent, "action_repeat", 1)
    for s in tracks:
        obs, _ = env.reset(seed=s)
        agent.reset(s)
        total = 0.0
        for t in range(1, 1001):
            obs, r, term, _, info = env.step(agent.predict(obs), render=t % rep == 0)
            total += r
            if term:
                break
        out.append({"seed": s, "reward": total, "frames": t, "lap_finished": bool(term and info.get("lap_finished", False)),
                    "tile_frac": env.tile_visited_count / len(env.track)})
    return out


def run(agent, tracks: list[int], jobs: int) -> list[dict]:
    chunks = [(str(agent), tracks[i::jobs * 4]) for i in range(jobs * 4)]
    with mp.get_context("spawn").Pool(jobs) as p:
        r = [x for c in p.imap_unordered(part, [c for c in chunks if c[1]]) for x in c]
    return sorted(r, key=lambda x: x["seed"])


def show(name: str, r: list[dict]) -> str:
    f = [x["frames"] for x in r if x["lap_finished"]]
    miss = [x["tile_frac"] for x in r if not x["lap_finished"]]
    return (f"{name}: laps {len(f)}/{len(r)}, frames {np.mean(f) if f else float('nan'):.1f}, reward {np.mean([x['reward'] for x in r]):.1f}, "
            f"failures near {sum(q >= 0.98 for q in miss)} far {sum(q < 0.98 for q in miss)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", type=Path, required=True)
    ap.add_argument("--seeds", choices=["train", "selection2"], default="train")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    s = json.loads((ROOT / "common/seeds.json").read_text())[a.seeds][a.start:]
    r = run(a.agent.resolve(), s[: a.n], a.jobs)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(r[0]))
            w.writeheader()
            w.writerows(r)
    print(show(str(a.agent), r))
