"""Improvement phase without new training (hypotheses H1, H2, H4 in EXPERIMENTS.md).

    python common/variants.py build                      # agent folders in runs/variants/
    python common/variants.py screen [name ...]          # train[1900:2000] -> results/screen/<name>.csv, finished ones are skipped
    python common/variants.py select <name>              # 50 selection tracks -> results/variant_<name>_selection50.csv
    python common/variants.py table

At most --jobs evaluations run at once. The PPO agents were trained on all train tracks, so screening compares variants; it is no estimate for new tracks.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from eval_when_done import ROOT, lap, rows

VAR, SCREEN = ROOT / "runs/variants", ROOT / "results/screen"
A, B = ROOT / "agents/agent_A_imitation", ROOT / "agents/agent_B_ppo"


def actor(u: int) -> dict:
    if u == 519:
        return torch.load(ROOT / "runs/eval_tmp/ppo_v3_u519/weights.pt", map_location="cpu")
    return torch.load(ROOT / f"runs/agent_B_ppo/ppo_v3/snap_u{u}.pt", map_location="cpu")["actor"]


def average(us: list[int]) -> dict:
    a = [actor(u) for u in us]
    return {k: torch.stack([x[k] for x in a]).mean(0) for k in a[0]}


def swap(s: str, old: str, new: str) -> str:
    assert s.count(old) == 1, old
    return s.replace(old, new)


def ppo(name: str, actors: list[dict], gas: float = 1.0, every: bool = False) -> None:
    d = VAR / name
    d.mkdir(parents=True, exist_ok=True)
    s = (B / "agent_template.py").read_text(encoding="utf-8")
    if len(actors) > 1:
        s = swap(s, """        self.model = _BetaActor()
        ckpt = torch.load(MODEL_DIR / "weights.pt", map_location="cpu")
        state_dict = ckpt["actor"] if isinstance(ckpt, dict) and "actor" in ckpt else ckpt
        self.model.load_state_dict(state_dict)
        self.model.eval()
""", """        self.models = []
        for state_dict in torch.load(MODEL_DIR / "weights.pt", map_location="cpu")["models"]:
            m = _BetaActor()
            m.load_state_dict(state_dict)
            self.models.append(m.eval())
""")
        s = swap(s, "a = self.model.deterministic_action(x)[0].numpy()",
                 "a = torch.stack([m.deterministic_action(x)[0] for m in self.models]).mean(0).numpy()")
    if every:  # H3: decide on every frame; the stack keeps the 2-frame spacing of the training
        i, j = s.index("        if self._t % self.action_repeat == 0"), s.index("        self._t += 1\n")
        s = s[:i] + """        gray = _rgb_to_gray(observation)
        self._stack = [gray] * 7 if self._stack is None else self._stack[1:] + [gray]
        with torch.no_grad():
            x = torch.from_numpy(np.stack(self._stack[::2])[None]).float()
            self._cached_action = _to_env_action(self.model.deterministic_action(x)[0].numpy())
""" + s[j:]
    if gas < 1.0:
        s = swap(s, "            self._cached_action = _to_env_action(a)\n", "            self._cached_action = _to_env_action(a)\n"
                 f"            self._cached_action[1] *= 1.0 - {1 - gas:.2f} * abs(self._cached_action[0])\n")
    (d / "agent.py").write_text(s, encoding="utf-8")
    (d / "config.json").write_text(json.dumps({"action_repeat": 2}))
    torch.save(actors[0] if len(actors) == 1 else {"models": actors}, d / "weights.pt")


def imitation(name: str, scale: float) -> None:
    """Gas times (1 - (1 - scale) * |steer|): full gas on straights, `scale` at full steering."""
    d = VAR / name
    d.mkdir(parents=True, exist_ok=True)
    s = swap((A / "agent_ensemble_template.py").read_text(encoding="utf-8"), "\nGAS_CUT = 0.6 ", f"\nGAS_CUT = {1 - scale:.1f} ")
    (d / "agent.py").write_text(s, encoding="utf-8")
    bc = ROOT / "runs/agent_A_bc"
    torch.save({"models": [torch.load(bc / p, map_location="cpu")["model"] for p in ("bc_v2/ckpt.pt", "bc_v3/ckpt.pt", "bc_v4/best.pt")]},
               d / "weights.pt")


def build() -> None:
    ups = sorted(int(p.stem[6:]) for p in (ROOT / "runs/agent_B_ppo/ppo_v3").glob("snap_u*.pt"))
    ppo("ppo_u519", [actor(519)])
    ppo("ppo_u1039", [actor(1039)])                             # the submitted one, reference
    ppo("ppo_avg_999_1039_1079", [average([999, 1039, 1079])])  # H1 around the best snapshot
    ppo("ppo_ens_519_999_1039", [actor(519), actor(999), actor(1039)])  # H2, the three best on the selection tracks
    for n in (3, 5, 8):
        ppo(f"ppo_avg_last{n}", [average(ups[-n:])])          # H1
    ppo("ppo_ens_last3", [actor(u) for u in ups[-3:]])          # H2
    ppo("ppo_u1039_every", [actor(1039)], every=True)           # H3
    for s in (0.8, 0.6, 0.4):                                   # H5
        ppo(f"ppo_u1039_gas{int(100 * s)}", [actor(1039)], gas=s)
    for s in (1.0, 0.8, 0.6, 0.4):                              # H4
        imitation(f"im_gas{int(100 * s)}", s)
    print("snapshots:", ups, "| variants:", sorted(p.name for p in VAR.iterdir()))


def command(name: str, out: Path, *extra: str) -> list[str]:
    return [sys.executable, "common/eval_harness.py", "--agent", str(VAR / name), "--out", str(out), *extra]


def screen(names: list[str], jobs: int) -> None:
    SCREEN.mkdir(parents=True, exist_ok=True)
    todo = [n for n in names or sorted(p.name for p in VAR.iterdir()) if not (SCREEN / f"{n}.csv").exists()]
    run: list[tuple[str, subprocess.Popen]] = []
    while todo or run:
        while todo and len(run) < jobs:
            n = todo.pop(0)
            run.append((n, subprocess.Popen(command(n, SCREEN / f"{n}.csv", "--seeds", "train", "--start", "1900"), cwd=ROOT, stdout=subprocess.DEVNULL)))
        time.sleep(5)
        for n, p in [x for x in run if x[1].poll() is not None]:
            run.remove((n, p))
            print(n, "ok" if p.returncode == 0 else f"FAILED {p.returncode}", flush=True)
    table()


def table() -> None:
    for p in sorted(SCREEN.glob("*.csv")) + sorted((ROOT / "results").glob("variant_*_selection50.csv")):
        r = list(rows(p).values())
        f = [int(x["frames"]) for x in r if lap(x)]
        print(f"{p.stem:40s} laps {len(f):3d}/{len(r)}  frames/lap {np.mean(f) if f else float('nan'):6.1f}  "
              f"reward {np.mean([float(x['reward']) for x in r]):6.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["build", "screen", "select", "table"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    if a.what == "build":
        build()
    elif a.what == "screen":
        screen(a.names, a.jobs)
    elif a.what == "select":
        for n in a.names:
            subprocess.run(command(n, ROOT / f"results/variant_{n}_selection50.csv", "--seeds", "selection"), cwd=ROOT, check=True)
    else:
        table()
