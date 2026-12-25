"""PPO from pixels, from scratch (second version of the PPO agent). Nothing comes from the teacher.

    python -m race.pixel_ppo2 --run p4 --hours 30

What is different from our first PPO agent: more environments, a wider actor, and an auxiliary loss: the actor's features must predict the simulator state that the critic sees (training only; the submitted actor sees pixels only). Phase 1 pays for tiles and laps
only. When 90 % of the undisturbed laps are finished, phase 2 adds a price per frame and a higher penalty for a missed tile.
Resumes from runs/race/<run>/ckpt.pt.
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

from race.env import N_FEAT
from race.student import STACK, Ema, Frames
from race.teacher import ROOT, seeds
from race.vec import Vec, low_priority


def critic() -> nn.Module:
    """Sees simulator state only. Training only, not part of the submitted agent."""
    return nn.Sequential(nn.Linear(N_FEAT, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1))


class PixelActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(STACK, 32, 8, 4), nn.ReLU(), nn.Conv2d(32, 64, 4, 2), nn.ReLU(), nn.Conv2d(64, 64, 3, 1), nn.ReLU(), nn.Flatten())
        self.fc = nn.Sequential(nn.Linear(64 * 64, 512), nn.ReLU())
        self.head, self.aux = nn.Linear(512, 4), nn.Linear(512, N_FEAT)
        with torch.no_grad():
            self.head.weight *= 0.01

    def forward(self, img: torch.Tensor) -> tuple[Beta, torch.Tensor]:
        z = self.fc(self.conv(img.float() / 255.0))
        a, b = (nn.functional.softplus(self.head(z)) + 1.0).chunk(2, -1)
        return Beta(a, b, validate_args=False), self.aux(z)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--hours", type=float, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--per-worker", type=int, default=16)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-end", type=float, default=0.05)
    ap.add_argument("--vlr", type=float, default=5e-4)
    ap.add_argument("--ent", type=float, default=0.002)
    ap.add_argument("--aux", type=float, default=0.5)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=1024)
    ap.add_argument("--kl", type=float, default=0.02)
    ap.add_argument("--disturb", type=float, default=0.3)
    ap.add_argument("--phase1", type=float, nargs=2, default=(0.0, 10.0), metavar=("FRAME_COST", "MISS"))
    ap.add_argument("--phase2", type=float, nargs=2, default=(0.04, 35.0), metavar=("FRAME_COST", "MISS"))
    ap.add_argument("--switch", type=float, default=0.9, help="share of finished undisturbed laps that starts phase 2")
    ap.add_argument("--snap-every", type=int, default=100)
    a = ap.parse_args()
    low_priority()
    torch.set_num_threads(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = ROOT / "runs/race" / a.run
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(a), indent=2))
    actor, crit = PixelActor().to(dev), critic().to(dev)
    opt, vopt = torch.optim.Adam(actor.parameters(), lr=a.lr, eps=1e-5), torch.optim.Adam(crit.parameters(), lr=a.vlr, eps=1e-5)
    ck, up, wall0, phase = run / "ckpt.pt", 0, 0.0, 1
    ema = Ema(actor, 0.98)
    if ck.exists():
        c = torch.load(ck, map_location=dev)
        actor.load_state_dict(c["actor"])
        crit.load_state_dict(c["critic"])
        opt.load_state_dict(c["opt"])
        vopt.load_state_dict(c["vopt"])
        up, wall0, ema.w, phase = c["update"], c["wall"], c["ema"], c["phase"]
    cost, miss = a.phase1 if phase == 1 else a.phase2
    vec = Vec(seeds("train"), a.workers, a.per_worker, rng_seed=200_000 + 100 * up, pixels=True, miss_penalty=miss, frame_cost=cost, disturb=a.disturb,
              half_clean=True)
    N, T = vec.n, a.steps
    fr = Frames(vec.m["img"], dev)
    S, F = torch.zeros(T, N, STACK, 96, 96, dtype=torch.uint8, device=dev), torch.zeros(T, N, N_FEAT, device=dev)
    X = torch.zeros(T, N, 2, device=dev)
    LP, R, D = (torch.zeros(T, N, device=dev) for _ in range(3))
    log = run / "log.csv"
    if not log.exists():
        log.write_text("update,decisions,wall_s,phase,laps,frames,tiles,kicked_laps,entropy,kl,value_loss,aux,lr,episodes\n")
    feat, eps, kicked, t0 = torch.from_numpy(vec.m["feat"].copy()).to(dev), [], [], time.time()
    while True:
        frac = (wall0 + time.time() - t0) / (3600 * a.hours)
        if frac >= 1:
            break
        lr = a.lr * max(a.lr_end, 1 - frac)
        for g in opt.param_groups:
            g["lr"] = lr
        for t in range(T):
            with torch.no_grad():
                d, _ = actor(fr.s)
                x = d.sample().clamp(1e-4, 1 - 1e-4)
                S[t], F[t], X[t], LP[t] = fr.s, feat, x, d.log_prob(x).sum(-1)
            m = vec.step(x.cpu().numpy())
            R[t], D[t] = torch.from_numpy(m["rew"].copy()).to(dev), torch.from_numpy(m["done"].astype(np.float32)).to(dev)
            for i in np.nonzero(m["done"])[0]:  # even environments run without disturbances
                (kicked if i % 2 else eps).append((int(m["lap"][i]), int(m["frames"][i]), float(m["tile_frac"][i])))
            feat = torch.from_numpy(m["feat"].copy()).to(dev)
            fr.push(m["img"], m["done"])
        with torch.no_grad():
            V, last = crit(F)[..., 0], crit(feat)[:, 0]
            A, adv = torch.zeros(T, N, device=dev), torch.zeros(N, device=dev)
            for t in reversed(range(T)):
                nx = last if t == T - 1 else V[t + 1]
                adv = R[t] + a.gamma * nx * (1 - D[t]) - V[t] + a.gamma * a.lam * (1 - D[t]) * adv
                A[t] = adv
            ret = (A + V).reshape(-1)
            s, f, x, lp, A = S.reshape(-1, STACK, 96, 96), F.reshape(-1, N_FEAT), X.reshape(-1, 2), LP.reshape(-1), A.reshape(-1)
            A = (A - A.mean()) / (A.std() + 1e-8)
        for _ in range(8):
            for ix in torch.randperm(N * T, device=dev).split(2048):
                vl = (crit(f[ix])[:, 0] - ret[ix]).pow(2).mean()
                vopt.zero_grad()
                vl.backward()
                nn.utils.clip_grad_norm_(crit.parameters(), 1.0)
                vopt.step()
        for _ in range(a.epochs):
            kls = []
            for ix in torch.randperm(N * T, device=dev).split(a.mb):
                d, z = actor(s[ix])
                nlp, ent = d.log_prob(x[ix]).sum(-1), d.entropy().sum(-1).mean()
                ratio = (nlp - lp[ix]).exp()
                pl = -torch.min(ratio * A[ix], ratio.clamp(1 - a.clip, 1 + a.clip) * A[ix]).mean()
                al = (z - f[ix]).pow(2).mean()
                opt.zero_grad()
                (pl - a.ent * (1 - frac) * ent + a.aux * al).backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                opt.step()
                kls.append(((ratio - 1) - (nlp - lp[ix])).mean().item())
            if np.mean(kls) > a.kl:
                break
        ema.update(actor)
        up += 1
        e, k = eps[-300:], kicked[-300:]
        laps = float(np.mean([q[0] for q in e])) if e else 0.0
        if phase == 1 and len(e) == 300 and laps >= a.switch:
            phase = 2
            vec.set(frame_cost=a.phase2[0], miss_penalty=a.phase2[1])
            print(f"phase 2 from update {up}", flush=True)
        wall = wall0 + time.time() - t0
        row = [up, up * N * T, round(wall), phase, round(laps, 3), round(float(np.mean([q[1] for q in e if q[0]] or [0])), 1),
               round(float(np.mean([q[2] for q in e] or [0])), 3), round(float(np.mean([q[0] for q in k] or [0])), 3), round(ent.item(), 3),
               round(float(np.mean(kls)), 4), round(vl.item(), 3), round(al.item(), 5), f"{lr:.1e}", len(eps)]
        with open(log, "a", newline="") as g:
            csv.writer(g).writerow(row)
        if up % 5 == 0:
            print(row, flush=True)
            torch.save({"actor": actor.state_dict(), "critic": crit.state_dict(), "opt": opt.state_dict(), "vopt": vopt.state_dict(), "ema": ema.w,
                        "update": up, "wall": wall, "phase": phase}, run / "tmp.pt")
            (run / "tmp.pt").replace(ck)
        if up % a.snap_every == 0:
            torch.save({"net": ema.w, "update": up}, run / f"snap_{up:05d}.pt")
    torch.save({"net": ema.w, "update": up}, run / "final.pt")
    vec.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
