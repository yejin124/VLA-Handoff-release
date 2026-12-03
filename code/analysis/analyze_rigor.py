"""Frame-grouped readouts of corruption level and sampling spread for Table S1.

Each target is scored with Ridge, a random forest, and histogram gradient
boosting on a PCA-30 front end fitted inside each training fold. The selected
probe is the better of Ridge and the random forest; the boosting score is
reported beside it. For spread, the selected probe also gets a 95%
frame-bootstrap interval (100 resamples) and a permutation reference (100
permutations). For corruption level, the reported permutation percentiles
(30 permutations) come from the top-scoring of all three probes, which is the
boosting probe in three runs, so the script permutes that probe. The bootstrap
and the permutations are descriptive references for the tested probe families.

All folds are the stored assignment of the reported table (see folds.py),
including those of the bootstrap resamples.

Usage: python code/analysis/analyze_rigor.py data/features/unc_probe_n17_XL
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from folds import reported_folds
from output import result_directory

if len(sys.argv) != 2:
    sys.exit(__doc__)
D = Path(sys.argv[1])
recs = [json.loads(line) for line in (D / "records.jsonl").read_text().splitlines()]
recs.sort(key=lambda r: (r["frame_idx"], r["corrupt"]))
X = np.stack([np.load(D / "phi" / (r["id"] + ".npy")).astype(np.float32) for r in recs])
cc = np.array([r["corrupt"] for r in recs])
astd = np.array([r["action_std_mean"] for r in recs])
grp = np.array([r["frame_idx"] for r in recs])
blocks = [np.where(grp == g)[0] for g in np.unique(grp)]       # rows of one frame, sorted by level
assert all(len(block) == 5 for block in blocks)
cv = reported_folds(D, grp)
rng = np.random.RandomState(0)

NPC = min(30, X.shape[0] - 5, X.shape[1])
PROBES = {
    "ridge": make_pipeline(StandardScaler(), PCA(NPC, random_state=0), Ridge(alpha=10.0)),
    "rf": make_pipeline(StandardScaler(), PCA(NPC, random_state=0),
                        RandomForestRegressor(150, max_depth=8, random_state=0, n_jobs=1)),
    "histgb": make_pipeline(StandardScaler(), PCA(NPC, random_state=0),
                            HistGradientBoostingRegressor(max_depth=3, random_state=0)),
}


def cvr2(est, y):
    return float(r2_score(y, cross_val_predict(est, X, y, cv=cv)))


def boot_ci(est, y, B=100):
    """Percentile interval over resampled frames; a frame's five levels stay together."""
    uniq = np.unique(grp)
    vals = []
    for b in range(B):
        sel = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(grp == g)[0] for g in sel])
        folds = reported_folds(D, grp[idx], resample=b)
        vals.append(r2_score(y[idx], cross_val_predict(est, X[idx], y[idx], cv=folds)))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def perm_null(est, y, P, scheme):
    """R^2 under label permutations that respect the frame groups.

    "between" moves each frame's label block intact to another frame. It keeps the
    order of corruption levels within a frame and breaks the frame-to-label
    correspondence, which suits spread. "within" shuffles labels inside each frame.
    Corruption level needs it because every frame has the same label block, so a
    between-frame move would change nothing.
    """
    null = []
    for _ in range(P):
        yp = y.copy()
        if scheme == "within":
            for block in blocks:
                yp[block] = y[rng.permutation(block)]
        else:
            for src, dst in enumerate(rng.permutation(len(blocks))):
                yp[blocks[dst]] = y[blocks[src]]
        null.append(cvr2(est, yp))
    return float(np.mean(null)), float(np.percentile(null, 95))


print(f"=== {D}  (n={len(recs)}, frames={len(blocks)}) ===")
out = {"n": len(recs), "frames": len(blocks)}
for target, y in (("corruption", cc), ("spread", astd)):
    print(f"\n[{target}]")
    scores = {name: cvr2(est, y) for name, est in PROBES.items()}
    for name, r2 in scores.items():
        print(f"  {name:8s} R2={r2:+.3f}")
    best = max(("ridge", "rf"), key=scores.get)
    row = {name: round(r2, 3) for name, r2 in scores.items()}
    row.update(best=best, best_r2=round(scores[best], 3))
    if target == "spread":
        lo, hi = boot_ci(PROBES[best], y)
        mean, p95 = perm_null(PROBES[best], y, P=100, scheme="between")
        row.update(ci95=[round(lo, 3), round(hi, 3)], clears_reference=bool(lo > p95))
        print(f"  -> best={best} R2={scores[best]:+.3f}  95% interval [{lo:+.3f},{hi:+.3f}]  "
              f"between-frame permutations: mean {mean:+.3f}, 95th percentile {p95:+.3f}")
        print(f"  -> lower bound {'exceeds' if lo > p95 else 'falls short of'} the reference", flush=True)
    else:
        top = max(scores, key=scores.get)       # the reported table permuted the top-scoring of all three
        mean, p95 = perm_null(PROBES[top], y, P=30, scheme="within")
        row.update(perm_null_probe=top)
        print(f"  -> best={best} R2={scores[best]:+.3f}  "
              f"within-frame permutations of {top}: mean {mean:+.3f}, 95th percentile {p95:+.3f}", flush=True)
    row.update(perm_null_mean=round(mean, 3), perm_null_95=round(p95, 3))
    out[target] = row
path = result_directory() / f"rigor_{D.name}.json"
path.write_text(json.dumps(out, indent=1) + "\n")
print("saved", path.name)
