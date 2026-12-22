"""Launch expert data-collection across a few worker processes (respecting
the shared-machine limit of <=3 concurrent workers), each covering a disjoint
slice of common/seeds.json's "train" seeds. Idempotent/resumable: shards that
already exist on disk are skipped, so re-running the same command after a
kill/reboot just picks up where it left off.

Workers run at BELOW_NORMAL priority (Windows) as instructed for this shared
box. Each worker is a plain `python expert/collect_data.py` subprocess using
the REAL gym env (rendering every frame, since Agent A's BC data must match
the pixel distribution the final CNN sees at inference).

Usage:
    python expert/run_collection.py --total-episodes 300 --shard-size 25 --workers 3
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable

try:
    BELOW_NORMAL = subprocess.BELOW_NORMAL_PRIORITY_CLASS  # type: ignore[attr-defined]
except AttributeError:
    BELOW_NORMAL = 0  # non-Windows fallback: no special flag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--total-episodes", type=int, default=300)
    ap.add_argument("--shard-size", type=int, default=25)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--start-offset", type=int, default=0, help="offset into train seeds to begin this batch")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "expert_bc")
    ap.add_argument("--params-file", type=Path, default=ROOT / "expert" / "best_params.json")
    ap.add_argument("--max-steps", type=int, default=1000)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    n_shards = (args.total_episodes + args.shard_size - 1) // args.shard_size

    jobs = []
    for i in range(n_shards):
        start = args.start_offset + i * args.shard_size
        count = min(args.shard_size, args.total_episodes - i * args.shard_size)
        out = args.out_dir / f"shard_{start:05d}_{start+count:05d}.npz"
        jobs.append((start, count, out))

    pending = [j for j in jobs if not j[2].exists()]
    done = [j for j in jobs if j[2].exists()]
    print(f"{len(done)}/{len(jobs)} shards already exist, {len(pending)} to collect")

    running = {}  # proc -> (job, log_file_handle)
    idx = 0
    t0 = time.perf_counter()
    while pending or running:
        while len(running) < args.workers and idx < len(pending):
            start, count, out = pending[idx]
            idx += 1
            log_path = out.with_suffix(".log")
            log_f = open(log_path, "w")
            cmd = [
                PY, str(ROOT / "expert" / "collect_data.py"),
                "--start", str(start), "--count", str(count),
                "--max-steps", str(args.max_steps),
                "--out", str(out),
                "--params-file", str(args.params_file),
            ]
            proc = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log_f, stderr=subprocess.STDOUT,
                                     creationflags=BELOW_NORMAL)
            running[proc] = ((start, count, out), log_f)
            print(f"launched shard start={start} count={count} -> {out.name} (pid={proc.pid})")

        time.sleep(2)
        finished = [p for p in running if p.poll() is not None]
        for p in finished:
            (start, count, out), log_f = running.pop(p)
            log_f.close()
            ok = out.exists()
            print(f"{'OK  ' if ok else 'FAIL'} shard start={start} count={count} rc={p.returncode}")

    elapsed = time.perf_counter() - t0
    print(f"\nall shards done in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
