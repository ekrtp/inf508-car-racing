"""Copy the best teacher of a sweep: 1 % more laps counts as much as 12 frames.

    python -m race.pick <out.pt> <run> <run> ...
"""
import json
import shutil
import sys

import torch

from race.teacher import ROOT

out, runs = sys.argv[1], sys.argv[2:]
res = {}
for r in runs:
    e = torch.load(ROOT / f"runs/race/{r}/best.pt", map_location="cpu")["eval"]
    res[r] = (100 * e["laps"] / e["n"] - e["frames"] / 12, e)
best = max(res, key=lambda r: res[r][0])
shutil.copy(ROOT / f"runs/race/{best}/best.pt", ROOT / out)
print(json.dumps({r: v[1] for r, v in res.items()}), "->", best)
(ROOT / out).with_suffix(".txt").write_text(str(json.loads((ROOT / f"runs/race/{best}/args.json").read_text())["frame_cost"]))
