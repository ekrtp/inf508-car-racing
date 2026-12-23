"""Measure PPO snapshots the way the submission will be graded: CPU, submission template, real env, 50 selection seeds.

    python common/snapshot_eval.py --ppo-run ppo_v3 --until 10:45

Why: training-side evaluation runs on the GPU with 20 seeds. The same weights finish 19/20 there and 15/20 on the CPU, because tiny
float differences grow into different laps. Picking "best.pt" by that number is mostly luck.

One evaluation at a time (CPU only). Order: current best.pt, one BC ensemble, then a snapshot after every 40th update.
ckpt.pt is copied only 8 s after a new row in metrics.csv: on Windows an open reader would make the trainer's atomic replace fail.
"""
import argparse
import csv
import datetime as dt
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from eval_when_done import ROOT, build, lap, paired, rows, start_eval, summary

EVERY = 40


def last_update(run: Path) -> int:
    with open(run / "metrics.csv", encoding="utf-8") as f:
        done = [ln for ln in f.read().split("\n")[1:] if ln.count(",") >= 11]
    return int(done[-1].split(",")[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppo-run", required=True)
    ap.add_argument("--until", default="10:45", help="start no new evaluation after this local time")
    a = ap.parse_args()
    h, m = map(int, a.until.split(":"))
    stop = dt.datetime.now().replace(hour=h, minute=m, second=0)
    run, res, tmp = ROOT / "runs/agent_B_ppo" / a.ppo_run, ROOT / "results", ROOT / "runs/eval_tmp"
    log = ROOT / f"runs/agent_B_ppo/{a.ppo_run}.log"
    table = res / f"agent_B_{a.ppo_run}_snapshots_cpu50.csv"
    if not table.exists():
        table.write_text("update,laps,n,frames_per_lap,reward_mean,reward_median,reward_min\n", encoding="utf-8")

    queue: list[tuple[str, int, Path, Path]] = []  # kind, update, agent folder, output csv

    def add_ppo(ckpt: Path) -> None:
        c = torch.load(ckpt, map_location="cpu")
        u = c["update"]
        out = res / f"agent_B_{a.ppo_run}_u{u}_selection50.csv"
        if not out.exists():
            queue.append(("ppo", u, build(tmp / f"{a.ppo_run}_u{u}", ROOT / "agents/agent_B_ppo/agent_template.py", c["actor"],
                                          {"action_repeat": 2}), out))

    first = run / "best_copy.pt"
    shutil.copy(run / "best.pt", first)
    add_ppo(first)
    for s in sorted(run.glob("snap_u*.pt")):  # snapshots left over from an interrupted session
        add_ppo(s)
    bc = ROOT / "runs/agent_A_bc"
    models = [torch.load(bc / p, map_location="cpu")["model"] for p in ("bc_v2/ckpt.pt", "bc_v3/ckpt.pt", "bc_v4/best.pt")]
    queue.append(("ens", 0, build(tmp / "bc_ens234", ROOT / "agents/agent_A_imitation/agent_ensemble_template.py",
                                  {"models": models}), res / "agent_A_bc_ens234_selection50.csv"))

    snapped = last_update(run) // EVERY
    seen, seen_t, job, proc, ended = -1, time.time(), None, None, False
    while True:
        u = last_update(run)
        if u != seen:
            seen, seen_t = u, time.time()
            if (u + 1) // EVERY > snapped:
                snapped = (u + 1) // EVERY
                time.sleep(8)
                snap = run / f"snap_u{u}.pt"
                shutil.copy(run / "ckpt.pt", snap)
                add_ppo(snap)
        if not ended:
            tail = log.read_text(encoding="utf-8", errors="replace").rstrip().splitlines()[-1]
            if tail.startswith("done") or time.time() - seen_t > 25 * 60:
                ended = True
                print(f"PPO run ended at update {u} ({'finished' if tail.startswith('done') else 'STALLED, check the log'})", flush=True)
                time.sleep(8)
                shutil.copy(run / "ckpt.pt", run / "snap_last.pt")
                add_ppo(run / "snap_last.pt")
        if proc and proc.poll() is not None:
            kind, upd, _, out = job
            if proc.returncode != 0 or not out.exists():
                print(f"EVALUATION FAILED: {out.name}, exit code {proc.returncode}", flush=True)
            else:
                d = summary(f"PPO u{upd}" if kind == "ppo" else "BC ensemble v2+v3+v4", out)
                if kind == "ens":
                    paired("ensemble", d, "bc_v2", rows(res / "agent_A_bc_v2_selection50.csv"))
                else:
                    f = [int(r["frames"]) for r in d.values() if lap(r)]
                    w = [float(r["reward"]) for r in d.values()]
                    with open(table, "a", newline="", encoding="utf-8") as g:
                        csv.writer(g).writerow([upd, len(f), len(d), round(float(np.mean(f)), 1) if f else "", round(np.mean(w), 1),
                                                round(np.median(w), 1), round(min(w), 1)])
            job = proc = None
        if proc is None:
            if queue and dt.datetime.now() < stop:
                job = queue.pop(0)
                proc = start_eval(job[2], job[3])
            elif ended or dt.datetime.now() >= stop:
                break
        time.sleep(5)
    print(table.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
