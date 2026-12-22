"""Generate three disjoint seed sets for CarRacing-v3 experiments.

Seeds 42 and 123 are validate.py's public tracks: they are NEVER put into
train/selection/test; they get their own "public" bucket for reporting only.

Run once; output is committed to common/seeds.json. Do not regenerate unless
you intend to redo every experiment (re-running changes which episodes are
"train" vs "selection" vs "test").
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "seeds.json"

PUBLIC = [42, 123]
N_TRAIN = 2000
N_SELECTION = 50
N_TEST = 100

# Gymnasium seeds are passed to env.reset(seed=...) -> internally used to seed
# np_random; valid range is any non-negative int below 2**31-1 is safest.
MAX_SEED = 2_000_000_000


def main():
    rng = np.random.default_rng(seed=2026)
    excluded = set(PUBLIC)
    pool_needed = N_TRAIN + N_SELECTION + N_TEST
    # Oversample then dedupe/exclude, draw without replacement.
    draw = rng.choice(MAX_SEED, size=pool_needed * 2, replace=False)
    picked = []
    for s in draw:
        s = int(s)
        if s in excluded:
            continue
        picked.append(s)
        excluded.add(s)
        if len(picked) >= pool_needed:
            break
    assert len(picked) == pool_needed, "ran out of unique seeds, widen MAX_SEED or oversample factor"

    train = sorted(picked[:N_TRAIN])
    selection = sorted(picked[N_TRAIN:N_TRAIN + N_SELECTION])
    test = sorted(picked[N_TRAIN + N_SELECTION:])

    assert set(train).isdisjoint(selection)
    assert set(train).isdisjoint(test)
    assert set(selection).isdisjoint(test)
    assert set(train).isdisjoint(PUBLIC)
    assert set(selection).isdisjoint(PUBLIC)
    assert set(test).isdisjoint(PUBLIC)

    data = {
        "public": PUBLIC,
        "train": train,
        "selection": selection,
        "test": test,
        "notes": (
            "public = validate.py tracks (42, 123); report only, never train/select on them. "
            "train = used for RL rollouts / imitation data collection. "
            "selection = checkpoint & hyperparameter choice only. "
            "test = frozen final models, evaluated once each, >=100 episodes."
        ),
    }
    OUT.write_text(json.dumps(data, indent=2))
    print(f"wrote {OUT} train={len(train)} selection={len(selection)} test={len(test)} public={PUBLIC}")


if __name__ == "__main__":
    main()
