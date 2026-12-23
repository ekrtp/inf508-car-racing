"""The one measurement on the 100 test tracks: both frozen agents, one after the other, same machine, one CPU thread each.

    python common/final_test.py --rehearse    # the 2 public tracks, writes to runs/, touches no test track
    python common/final_test.py --frozen      # the real run; refuses to start a second time

results/test100_freeze.json is written BEFORE the first episode: weights and code hashes, commit, time. A crash therefore stays visible.
"""
import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUB = ROOT / "submission/Group_winnersHaveMoreTokens"
AGENTS = ("Imitation_CNN", "PPO_Beta")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n") if p.suffix != ".pt" else p.read_bytes()).hexdigest()


def git(*a: str) -> str:
    return subprocess.check_output(["git", *a], cwd=ROOT, text=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--rehearse", action="store_true")
    g.add_argument("--frozen", action="store_true")
    a = ap.parse_args()
    out = ROOT / ("results" if a.frozen else "runs/rehearsal")
    out.mkdir(parents=True, exist_ok=True)
    freeze = out / "test100_freeze.json"
    if a.frozen:
        if freeze.exists():
            raise SystemExit(f"{freeze} exists: the test tracks were already used")
        if git("status", "--porcelain", "--", "submission", "common/eval_harness.py", "common/seeds.json"):
            raise SystemExit("commit the frozen agents first")
    hashes = {n: {f.name: sha(f) for f in sorted((SUB / n).iterdir()) if f.name in ("agent.py", "weights.pt", "config.json")} for n in AGENTS}
    info = {"started": dt.datetime.now().isoformat(timespec="seconds"), "commit": git("rev-parse", "HEAD"), "python": platform.python_version(),
            "platform": platform.platform(), "sha256": hashes}
    freeze.write_text(json.dumps(info, indent=2))
    for n in AGENTS:
        subprocess.run([sys.executable, "common/eval_harness.py", "--agent", str(SUB / n), "--seeds", "test" if a.frozen else "public",
                        "--out", str(out / f"test100_{n}.csv")], cwd=ROOT, check=True)
    info["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    freeze.write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
