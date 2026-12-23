"""PPO from pixels, stage 3: continues the submitted PPO actor. Nothing comes from the teacher.

    python -m race.pixel_ppo --run p3 --init runs/agent_B_ppo/ppo_v3/snap_u1039.pt --hours 12

What changed against stage 2: the episode ends at the first missed tile (so a skipped tile costs the rest of the lap), more environments, a new critic that sees
simulator state only (training only, as before), lower learning rate and averaged actor weights. Resumes from runs/race/<run>/ckpt.pt.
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

from agents.agent_B_ppo.model import BetaActor
from race.env import N_FEAT
from race.student import STACK, Ema, Frames
from race.teacher import ROOT, seeds
from race.vec import Vec, low_priority


def critic() -> nn.Module:
    return nn.Sequential(nn.Linear(N_FEAT, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--hours", type=float, default=12)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--per-worker", type=int, default=8)
    ap.add_argument("--steps", type=int, default=384)
    ap.add_argument("--gamma", type=float, default=0.995)
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lr-end", type=float, default=0.1)
    ap.add_argument("--vlr", type=float, default=5e-4)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--clip", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mb", type=int, default=512)
    ap.add_argument("--kl", type=float, default=0.015)
    ap.add_argument("--miss", type=float, default=10.0)
    ap.add_argument("--frame-cost", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=8, help="updates that train the new critic only")
    ap.add_argument("--snap-every", type=int, default=100)
    a = ap.parse_args()
    low_priority()
    torch.set_num_threads(1)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run = ROOT / "runs/race" / a.run
    run.mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(a), indent=2))
    actor, crit = BetaActor().to(dev), critic().to(dev)
    ck, up, wall0 = run / "ckpt.pt", 0, 0.0
    c = torch.load(ck if ck.exists() else ROOT / a.init, map_location=dev)
    actor.load_state_dict(c.get("actor", c))
    opt, vopt = torch.optim.Adam(actor.parameters(), lr=a.lr, eps=1e-5), torch.optim.Adam(crit.parameters(), lr=a.vlr, eps=1e-5)
    ema = Ema(actor, 0.98)
    if ck.exists():
        crit.load_state_dict(c["critic"])
        opt.load_state_dict(c["opt"])
        vopt.load_state_dict(c["vopt"])
        up, wall0, ema.w = c["update"], c["wall"], c["ema"]
    vec = Vec(seeds("train"), a.workers, a.per_worker, rng_seed=90_000 + 100 * up, pixels=True, miss_penalty=a.miss, frame_cost=a.frame_cost)
    N, T = vec.n, a.steps
    fr = Frames(vec.m["img"], dev)
    S, F = torch.zeros(T, N, STACK, 96, 96, dtype=torch.uint8, device=dev), torch.zeros(T, N, N_FEAT, device=dev)
    X = torch.zeros(T, N, 2, device=dev)
    LP, R, D = (torch.zeros(T, N, device=dev) for _ in range(3))
    log = run / "log.csv"
    if not log.exists():
        log.write_text("update,decisions,wall_s,laps,frames,tiles,entropy,kl,value_loss,lr,episodes\n")
    feat, eps, t0 = torch.from_numpy(vec.m["feat"].copy()).to(dev), [], time.time()
    while True:
        wall = wall0 + time.time() - t0
        frac = wall / (3600 * a.hours)
        if frac >= 1:
            break
        lr = a.lr * max(a.lr_end, 1 - frac)
        for g in opt.param_groups:
            g["lr"] = lr
        for t in range(T):
            with torch.no_grad():
                d = actor(fr.s.float() / 255.0)
                x = d.sample().clamp(1e-4, 1 - 1e-4)
                S[t], F[t], X[t], LP[t] = fr.s, feat, x, d.log_prob(x).sum(-1)
            m = vec.step(x.cpu().numpy())
            R[t], D[t] = torch.from_numpy(m["rew"].copy()).to(dev), torch.from_numpy(m["done"].astype(np.float32)).to(dev)
            for i in np.nonzero(m["done"])[0]:
                eps.append((int(m["lap"][i]), int(m["frames"][i]), float(m["tile_frac"][i])))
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
        for _ in range(10):  # the critic is a small network: train it more often than the actor
            for ix in torch.randperm(N * T, device=dev).split(2048):
                vl = (crit(f[ix])[:, 0] - ret[ix]).pow(2).mean()
                vopt.zero_grad()
                vl.backward()
                nn.utils.clip_grad_norm_(crit.parameters(), 1.0)
                vopt.step()
        kls, ent = [0.0], torch.zeros(1)
        if up >= a.warmup:
            for _ in range(a.epochs):
                kls = []
                for ix in torch.randperm(N * T, device=dev).split(a.mb):
                    d = actor(s[ix].float() / 255.0)
                    nlp, ent = d.log_prob(x[ix]).sum(-1), d.entropy().sum(-1).mean()
                    ratio = (nlp - lp[ix]).exp()
                    pl = -torch.min(ratio * A[ix], ratio.clamp(1 - a.clip, 1 + a.clip) * A[ix]).mean()
                    opt.zero_grad()
                    (pl - a.ent * ent).backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
                    opt.step()
                    kls.append(((ratio - 1) - (nlp - lp[ix])).mean().item())
                if np.mean(kls) > a.kl:
                    break
            ema.update(actor)
        up += 1
        e = eps[-400:]
        row = [up, up * N * T, round(wall0 + time.time() - t0), round(np.mean([q[0] for q in e]), 3), round(np.mean([q[1] for q in e if q[0]] or [0]), 1),
               round(np.mean([q[2] for q in e]), 3), round(ent.item(), 3), round(float(np.mean(kls)), 4), round(vl.item(), 3), f"{lr:.1e}", len(eps)]
        with open(log, "a", newline="") as g:
            csv.writer(g).writerow(row)
        if up % 5 == 0:
            print(row, flush=True)
            torch.save({"actor": actor.state_dict(), "critic": crit.state_dict(), "opt": opt.state_dict(), "vopt": vopt.state_dict(), "ema": ema.w,
                        "update": up, "wall": wall0 + time.time() - t0}, run / "tmp.pt")
            (run / "tmp.pt").replace(ck)
        if up % a.snap_every == 0:
            torch.save({"actor": ema.w, "raw": actor.state_dict(), "update": up}, run / f"snap_{up:05d}.pt")
    torch.save({"actor": ema.w, "raw": actor.state_dict(), "update": up}, run / "final.pt")
    vec.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
