"""On-line DAgger: a CNN that sees pixels drives, the teacher labels every state it reaches, the CNN learns from a replay buffer meanwhile.

    python -m race.distill --run d1 --teacher runs/race/t1/best.pt --hours 8

Writes runs/race/<run>/ckpt.pt (resumable), snap_<k>.pt (averaged weights) and log.csv. Laps in the log are laps of the student on train tracks in
environments without disturbances.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from race.env import N_FEAT
from race.student import STACK, Ema, Frames, Student
from race.teacher import ROOT, Teacher, seeds
from race.vec import Vec, low_priority


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--init", default=None)
    ap.add_argument("--hours", type=float, default=8)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--per-worker", type=int, default=8)
    ap.add_argument("--buffer", type=int, default=250_000, help="images in RAM, 9.2 kB each")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--updates", type=int, default=2, help="gradient steps per environment step")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--aux", type=float, default=0.05)
    ap.add_argument("--beta-steps", type=int, default=4000, help="environment steps over which the teacher hands over the wheel")
    ap.add_argument("--disturb", type=float, default=0.7)
    ap.add_argument("--width", type=int, default=1)
    ap.add_argument("--snap-min", type=float, default=30)
    a = ap.parse_args()
    low_priority()
    torch.set_num_threads(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = ROOT / "runs/race" / a.run
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(a), indent=2))
    teacher = Teacher().to(dev)
    teacher.load_state_dict(torch.load(ROOT / a.teacher, map_location=dev)["net"])
    net = Student(N_FEAT, a.width).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    step, wall0, snap = 0, 0.0, 0
    ck = run / "ckpt.pt"
    if ck.exists():
        c = torch.load(ck, map_location=dev)
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        step, wall0, snap = c["step"], c["wall"], c["snap"]
    elif a.init:
        net.load_state_dict(torch.load(ROOT / a.init, map_location=dev)["net"])
    ema = Ema(net, 0.9995)
    if ck.exists():
        ema.w = c["ema"]

    vec = Vec(seeds("train"), a.workers, a.per_worker, rng_seed=50_000 + step, pixels=True, disturb=a.disturb, half_clean=True)
    N, L = vec.n, a.buffer // (a.workers * a.per_worker)
    imgs = np.zeros((L, N, 96, 96), np.uint8)
    lab, feats, age = np.zeros((L, N, 2), np.float32), np.zeros((L, N, N_FEAT), np.float32), np.zeros((L, N), np.int32)
    rng = np.random.default_rng(step)
    fr = Frames(vec.m["img"], dev)
    stack, cur = fr.s, np.zeros(N, np.int32)
    log = run / "log.csv"
    if not log.exists():
        log.write_text("step,frames,wall_s,loss,aux,clean_laps,clean_frames,kicked_laps,episodes\n")
    t0, tl, ts = time.time(), time.time(), time.time() + 60 * a.snap_min
    eps, losses, filled = [], [], 0
    while True:
        wall = wall0 + time.time() - t0
        frac = wall / (3600 * a.hours)
        if frac >= 1:
            break
        for g in opt.param_groups:
            g["lr"] = a.lr * max(0.02, 0.5 * (1 + math.cos(math.pi * frac))) * min(1.0, (filled + 1) / 200)
        p = step % L
        f = torch.from_numpy(vec.m["feat"].copy()).to(dev)
        with torch.no_grad():
            y = teacher.mode(f)
            x = net(stack)[0]
        imgs[p], feats[p], lab[p], age[p] = vec.m["img"], vec.m["feat"], y.cpu().numpy(), cur
        beta = max(0.0, 1 - step / a.beta_steps)
        who = rng.random(N) < beta
        act = np.where(who[:, None], lab[p], x.cpu().numpy())
        vec.send(act)
        step, filled = step + 1, min(filled + 1, L)
        if filled > 100:
            for _ in range(a.updates):
                i, j = rng.integers(0, filled - 1, a.batch), rng.integers(0, N, a.batch)
                i = (p - i) % L
                k = np.minimum(np.arange(STACK - 1, -1, -1)[None], np.minimum(age[i, j], (i - p - 1) % L)[:, None])  # not before the episode or the oldest row
                b = torch.from_numpy(imgs[(i[:, None] - k) % L, j[:, None]]).to(dev, non_blocking=True)
                out, aux = net(b)
                e = (out - torch.from_numpy(lab[i, j]).to(dev)) * torch.tensor([2.0, 1.43], device=dev)  # scale of steering and gas
                l1, l2 = torch.nn.functional.smooth_l1_loss(e, torch.zeros_like(e), beta=0.1), (aux - torch.from_numpy(feats[i, j]).to(dev)).pow(2).mean()
                opt.zero_grad()
                (l1 + a.aux * l2).backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                ema.update(net)
            losses.append((l1.item(), l2.item()))
        m = vec.wait()
        for i in np.nonzero(m["done"])[0]:
            if beta == 0:
                eps.append((i % 2 == 0, int(m["lap"][i]), int(m["frames"][i])))
        cur = np.where(m["done"], 0, cur + 1).astype(np.int32)
        stack = fr.push(m["img"], m["done"])
        if time.time() - tl > 120:
            tl = time.time()
            e = eps[-600:]
            c0, c1 = [q for q in e if q[0]], [q for q in e if not q[0]]
            row = [step, 2 * step * N, round(wall), *np.round(np.mean(losses[-1000:] or [(0, 0)], 0), 5), round(np.mean([q[1] for q in c0]), 3) if c0 else "",
                   round(np.mean([q[2] for q in c0 if q[1]] or [0]), 1), round(np.mean([q[1] for q in c1]), 3) if c1 else "", len(eps)]
            with open(log, "a", newline="") as g:
                csv.writer(g).writerow(row)
            print(row, flush=True)
            torch.save({"net": net.state_dict(), "ema": ema.w, "opt": opt.state_dict(), "step": step, "wall": wall, "snap": snap}, run / "tmp.pt")
            (run / "tmp.pt").replace(ck)
        if time.time() > ts:
            ts, snap = time.time() + 60 * a.snap_min, snap + 1
            torch.save({"net": ema.w, "step": step, "width": a.width}, run / f"snap_{snap:03d}.pt")
    torch.save({"net": ema.w, "step": step, "width": a.width}, run / "final.pt")
    vec.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
