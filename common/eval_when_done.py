"""Overnight chain: evaluate the best PPO checkpoint now, wait for a BC run, evaluate its best epoch, print a paired table.

    python common/eval_when_done.py --bc-run bc_v4 --ppo-run ppo_v3 --tag night1

Every evaluation goes through common/eval_harness.py: submission code, real env, all 50 selection seeds.
train_bc.py keeps only its latest checkpoint, so the wait loop also saves the epoch with the lowest validation loss.
"""
import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent


def build(folder: Path, template: Path, weights: dict, config: dict | None = None) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy(template, folder / "agent.py")
    torch.save(weights, folder / "weights.pt")
    if config:
        (folder / "config.json").write_text(json.dumps(config))
    return folder


def start_eval(folder: Path, out: Path) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "common/eval_harness.py", "--agent", str(folder), "--seeds", "selection",
                             "--out", str(out)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)


def rows(p: Path) -> dict:
    with open(p, encoding="utf-8") as f:
        return {r["seed"]: r for r in csv.DictReader(f)}


def lap(r: dict) -> bool:
    return r["lap_finished"] == "True"


def summary(name: str, p: Path) -> dict:
    d = rows(p)
    f = [int(r["frames"]) for r in d.values() if lap(r)]
    w = np.array([float(r["reward"]) for r in d.values()])
    print(f"{name}: laps {sum(map(lap, d.values()))}/{len(d)}, frames/lap {np.mean(f) if f else float('nan'):.1f}, reward mean "
          f"{w.mean():.1f} median {np.median(w):.1f} min {w.min():.1f}, predict ms "
          f"{np.mean([float(r['predict_ms_mean']) for r in d.values()]):.2f}")
    print("   failed (seed: tiles):", {s: round(float(r["tile_frac"]), 3) for s, r in d.items() if not lap(r)}, flush=True)
    return d


def paired(a_name: str, a: dict, b_name: str, b: dict) -> None:
    x = sum(lap(a[s]) and not lap(b[s]) for s in a)
    y = sum(lap(b[s]) and not lap(a[s]) for s in a)
    n = x + y
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n) if n else 1.0
    both = [int(a[s]["frames"]) - int(b[s]["frames"]) for s in a if lap(a[s]) and lap(b[s])]
    print(f"{a_name} vs {b_name}: only {a_name} finishes {x}, only {b_name} {y}, McNemar p={p:.3f}; on {len(both)} tracks both "
          f"finish, {a_name} needs {np.mean(both) if both else float('nan'):+.1f} frames", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bc-run", required=True)
    ap.add_argument("--ppo-run", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stall-min", type=float, default=20, help="the BC run counts as ended after this long without a new epoch")
    a = ap.parse_args()
    tmp, res = ROOT / "runs" / "eval_tmp", ROOT / "results"

    ck = torch.load(ROOT / f"runs/agent_B_ppo/{a.ppo_run}/best.pt", map_location="cpu")
    ppo_out = res / f"agent_B_{a.ppo_run}_u{ck['update']}_selection50.csv"
    print(f"PPO best: update {ck['update']}, step {ck['global_step']}, training-side eval {ck['eval']}", flush=True)
    ppo = start_eval(build(tmp / f"ppo_{a.tag}", ROOT / "agents/agent_B_ppo/agent_template.py", ck["actor"],
                           {"action_repeat": 2}), ppo_out)

    run = ROOT / f"runs/agent_A_bc/{a.bc_run}"
    best = run / "best.pt"
    log = ROOT / f"runs/agent_A_bc/{a.bc_run}_train.log"
    last_epoch, last_change, ppo_done = -1, time.time(), False
    while True:
        if not ppo_done and ppo.poll() is not None:
            ppo_done = True
            summary("PPO", ppo_out)
        try:
            c = torch.load(run / "ckpt.pt", map_location="cpu")
        except Exception:  # being written right now
            time.sleep(5)
            continue
        if c["epoch"] != last_epoch:
            last_epoch, last_change = c["epoch"], time.time()
            if c["epochs_since_improvement"] == 0 or not best.exists():
                torch.save({"model": c["model"], "epoch": c["epoch"], "val_loss": c["best_val_loss"]}, best)
        ended = log.read_text(encoding="utf-8", errors="replace").rstrip().splitlines()[-1].startswith("done")
        if ended or time.time() - last_change > a.stall_min * 60:
            print(f"BC run ended at epoch {last_epoch + 1} ({'finished' if ended else 'NO NEW EPOCH, check the log'})", flush=True)
            break
        time.sleep(15)
    if not ppo_done:
        ppo.wait()
        summary("PPO", ppo_out)

    b = torch.load(best, map_location="cpu")
    print(f"BC best: epoch {b['epoch'] + 1}, val loss {b['val_loss']:.5f}", flush=True)
    bc_out = res / f"agent_A_{a.bc_run}_selection50.csv"
    start_eval(build(tmp / a.bc_run, ROOT / "agents/agent_A_imitation/agent_template.py", b["model"]), bc_out).wait()

    new, old, pp = summary(a.bc_run, bc_out), summary("bc_v2", res / "agent_A_bc_v2_selection50.csv"), rows(ppo_out)
    paired(a.bc_run, new, "bc_v2", old)
    paired("PPO", pp, a.bc_run, new)
    paired("PPO", pp, "bc_v2", old)


if __name__ == "__main__":
    main()
