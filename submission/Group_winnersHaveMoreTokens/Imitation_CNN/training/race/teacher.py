"""PPO on simulator state: trains the TEACHER of the imitation agent. No images, so it runs about 50 times faster than PPO from pixels.

    python -m race.teacher --run t1 --total 60e6
    python -m race.teacher --run t1 --eval 200          # 200 train tracks, deterministic, no early end

Resumes from runs/race/<run>/ckpt.pt. The teacher is never part of a submitted agent.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Beta

from race.env import N_FEAT, RaceEnv
from race.vec import Vec, low_priority

ROOT = Path(__file__).resolve().parent.parent


class Teacher(nn.Module):
    def __init__(self, nf: int = N_FEAT, h: int = 256):
        super().__init__()
        def mlp(out: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(nf, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, out))
        self.pi, self.v = mlp(4), mlp(1)
        with torch.no_grad():
            self.pi[-1].weight *= 0.01

    def params(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = (nn.functional.softplus(self.pi(f)) + 1.0).chunk(2, -1)
        return a, b

    def mode(self, f: torch.Tensor) -> torch.Tensor:
        a, b = self.params(f)
        return ((a - 1 + 1e-6) / (a + b - 2 + 2e-6)).clamp(0, 1)


def seeds(name: str) -> list[int]:
    return json.loads((ROOT / "common/seeds.json").read_text())[name]


def evaluate(net: Teacher, tracks: list[int], repeat: int = 2) -> dict:
    env = RaceEnv(tracks, repeat=repeat, end_on_miss=False)
    laps, frames, frac = 0, [], []
    for s in tracks:
        env.reset(s)
        done = False
        while not done and not env.missed:  # a missed tile already decides the lap
            with torch.no_grad():
                x = net.mode(torch.from_numpy(env.features())[None])[0].numpy()
            _, done, info = env.step(x)
        laps += info["lap"]
        frac.append(info["tile_frac"])
        if info["lap"]:
            frames.append(info["frames"])
    return {"laps": laps, "n": len(tracks), "frames": float(np.mean(frames)) if frames else float("nan"), "tiles": float(np.mean(frac))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--total", type=float, default=60e6, help="decisions")
    ap.add_argument("--stop-at", type=float, default=0, help="end after this many decisions; the learning rate stays planned over --total")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--per-worker", type=int, default=16)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ent", type=float, default=0.002)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--mb", type=int, default=2048)
    ap.add_argument("--kl", type=float, default=0.02)
    ap.add_argument("--frame-cost", type=float, default=0.0)
    ap.add_argument("--miss", type=float, default=10.0)
    ap.add_argument("--grass-cost", type=float, default=0.0)
    ap.add_argument("--disturb", type=float, default=0.3)
    ap.add_argument("--init", default=None)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval", type=int, default=0)
    a = ap.parse_args()
    run = ROOT / "runs/race" / a.run
    run.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if a.eval:
        net = Teacher()
        net.load_state_dict(torch.load(run / "ckpt.pt", map_location="cpu")["net"])
        print(evaluate(net, seeds("train")[-a.eval:], a.repeat))
        return

    low_priority()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = Teacher().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, eps=1e-5)
    up, wall0, best = 0, 0.0, -1e9
    ck = run / "ckpt.pt"
    if ck.exists() or a.init:
        c = torch.load(ck if ck.exists() else a.init, map_location=dev)
        net.load_state_dict(c["net"])
        if ck.exists():
            opt.load_state_dict(c["opt"])
            up, wall0, best = c["update"], c["wall"], c["best"]
    (run / "args.json").write_text(json.dumps(vars(a), indent=2))
    vec = Vec(seeds("train"), a.workers, a.per_worker, rng_seed=10_000 * (up + 1), repeat=a.repeat, frame_cost=a.frame_cost, miss_penalty=a.miss,
              grass_cost=a.grass_cost, disturb=a.disturb)
    N, T = vec.n, a.steps
    total = int(a.total) // (N * T)
    end = min(total, int(a.stop_at) // (N * T)) if a.stop_at else total
    log = run / "log.csv"
    if not log.exists():
        log.write_text("update,decisions,wall_s,ep_laps,ep_frames,ep_tiles,entropy,kl,value_loss,eval_laps,eval_n,eval_frames\n")
    feat = torch.from_numpy(vec.m["feat"].copy()).to(dev)
    t0, eps = time.time(), []
    F, X = torch.zeros(T, N, N_FEAT, device=dev), torch.zeros(T, N, 2, device=dev)
    LP, V, R, D = (torch.zeros(T, N, device=dev) for _ in range(4))
    while up < end:
        lr = a.lr * max(0.05, 1 - up / total)
        for g in opt.param_groups:
            g["lr"] = lr
        for t in range(T):
            with torch.no_grad():
                al, be = net.params(feat)
                d = Beta(al, be)
                x = d.sample().clamp(1e-4, 1 - 1e-4)
                F[t], X[t], LP[t], V[t] = feat, x, d.log_prob(x).sum(-1), net.v(feat)[:, 0]
            m = vec.step(x.cpu().numpy())
            R[t], D[t] = torch.from_numpy(m["rew"].copy()).to(dev), torch.from_numpy(m["done"].astype(np.float32)).to(dev)
            for i in np.nonzero(m["done"])[0]:
                eps.append((int(m["lap"][i]), int(m["frames"][i]), float(m["tile_frac"][i])))
            feat = torch.from_numpy(m["feat"].copy()).to(dev)
        with torch.no_grad():
            last, adv, A = net.v(feat)[:, 0], torch.zeros(N, device=dev), torch.zeros(T, N, device=dev)
            for t in reversed(range(T)):
                nx = last if t == T - 1 else V[t + 1]
                adv = R[t] + a.gamma * nx * (1 - D[t]) - V[t] + a.gamma * a.lam * (1 - D[t]) * adv
                A[t] = adv
            ret = (A + V).reshape(-1)
            f, x, lp, A = F.reshape(-1, N_FEAT), X.reshape(-1, 2), LP.reshape(-1), A.reshape(-1)
            A = (A - A.mean()) / (A.std() + 1e-8)
        for _ in range(a.epochs):
            kls = []
            for ix in torch.randperm(N * T, device=dev).split(a.mb):
                al, be = net.params(f[ix])
                d = Beta(al, be)
                nlp, ent = d.log_prob(x[ix]).sum(-1), d.entropy().sum(-1).mean()
                ratio = (nlp - lp[ix]).exp()
                pl = -torch.min(ratio * A[ix], ratio.clamp(0.8, 1.2) * A[ix]).mean()
                vl = (net.v(f[ix])[:, 0] - ret[ix]).pow(2).mean()
                opt.zero_grad()
                (pl - a.ent * ent + 0.5 * vl).backward()
                nn.utils.clip_grad_norm_(net.pi.parameters(), 0.5)
                nn.utils.clip_grad_norm_(net.v.parameters(), 0.5)
                opt.step()
                kls.append(((ratio - 1) - (nlp - lp[ix])).mean().item())
            if np.mean(kls) > a.kl:
                break
        up += 1
        ev = {"laps": "", "n": "", "frames": ""}
        if up % a.eval_every == 0 or up == end:
            cpu = Teacher()
            cpu.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()})
            ev = evaluate(cpu, seeds("train")[-100:], a.repeat)
            score = 100 * ev["laps"] / ev["n"] - (ev["frames"] if ev["laps"] else 1000) / 12  # 1 % more laps is worth 12 frames
            if score > best:
                best = score
                torch.save({"net": net.state_dict(), "update": up, "eval": ev}, run / "best.pt")
        if up % 10 == 0 or ev["n"]:
            e = eps[-300:]
            row = [up, up * N * T, round(wall0 + time.time() - t0), round(float(np.mean([q[0] for q in e])), 3), round(float(np.mean([q[1] for q in e if q[0]] or [0]))),
                   round(float(np.mean([q[2] for q in e])), 3), round(ent.item(), 3), round(float(np.mean(kls)), 4), round(vl.item(), 3), ev["laps"], ev["n"],
                   ev["frames"] and round(ev["frames"], 1)]
            with open(log, "a", newline="") as g:
                csv.writer(g).writerow(row)
            print(row, flush=True)
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "update": up, "wall": wall0 + time.time() - t0, "best": best}, run / "tmp.pt")
            (run / "tmp.pt").replace(ck)
    vec.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
