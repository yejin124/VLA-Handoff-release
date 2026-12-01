"""Evaluate frame-grouped readouts of corruption level and sampling spread.

The bootstrap and permutations give descriptive references for the tested
probe families. Run with a data/features/unc_probe_*_XL directory argument.
"""

import os, sys, json
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, GroupKFold, KFold
from sklearn.metrics import r2_score

D = sys.argv[1] if len(sys.argv) > 1 else "../../data/features/unc_probe_n15_droid"
recs = [json.loads(l) for l in open(os.path.join(D, "records.jsonl"))]
recs.sort(key=lambda r: (r.get("frame_idx", 0), r["corrupt"]))
X = np.stack([np.load(os.path.join(D, "phi", r["id"] + ".npy")).astype(np.float32) for r in recs])
cc = np.array([r["corrupt"] for r in recs])
astd = np.array([r["action_std_mean"] for r in recs])
grp = np.array([r.get("frame_idx", i) for i, r in enumerate(recs)])
has_groups = len(set(grp)) > 5
cv = GroupKFold(5) if has_groups else KFold(5, shuffle=True, random_state=0)
rng = np.random.RandomState(0)

# PCA front-end keeps the strong nonlinear ceiling fast enough to bootstrap/permute.
NPC = min(30, X.shape[0] - 5, X.shape[1])
PROBES = {
    "ridge": make_pipeline(StandardScaler(), PCA(NPC, random_state=0), Ridge(alpha=10.0)),
    "rf": make_pipeline(StandardScaler(), PCA(NPC, random_state=0),
                        RandomForestRegressor(150, max_depth=8, random_state=0, n_jobs=1)),
    "histgb(ceiling)": make_pipeline(StandardScaler(), PCA(NPC, random_state=0),
                        HistGradientBoostingRegressor(max_depth=3, random_state=0)),
}


def cvr2(est, y):
    kw = {"groups": grp} if has_groups else {}
    return float(r2_score(y, cross_val_predict(est, X, y, cv=cv, **kw)))


def boot_ci(est, y, B=100):
    """Bootstrap over GROUPS (frames) to respect the CV unit."""
    uniq = np.unique(grp); vals = []
    for _ in range(B):
        sel = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([np.where(grp == g)[0] for g in sel])
        if len(set(y[idx])) < 3:
            continue
        try:
            gg = grp[idx]
            cvb = GroupKFold(min(5, len(np.unique(gg)))) if has_groups else KFold(5, shuffle=True, random_state=1)
            kw = {"groups": gg} if has_groups else {}
            vals.append(r2_score(y[idx], cross_val_predict(est, X[idx], y[idx], cv=cvb, **kw)))
        except Exception:
            continue
    return (np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan)


def perm_null(est, y, P=100, scheme="between"):
    """Null R^2 under group-respecting label permutation (round-4 fix, R1-W2).
    scheme="between": each frame-group's label block moves intact to another
      group, preserving the order of corruption levels within each source frame
      while breaking the X<->y correspondence. Right null for action_std, whose
      variation is frame-level. A global row shuffle is anticonservative here
      because near-duplicate frames make shuffled labels look harder than they are.
    scheme="within": labels are shuffled inside each group. Required for
      content_c, whose label block {0,...,1} is identical in every group, making
      a between-group block move a no-op (degenerate null = actual)."""
    gidx = [np.where(grp == g)[0] for g in np.unique(grp)]  # index blocks, in-group order (sorted by c)
    null = []
    if scheme == "within":
        for _ in range(P):
            yp = y.copy()
            for gi in gidx:
                yp[gi] = y[rng.permutation(gi)]
            try:
                null.append(cvr2(est, yp))
            except Exception:
                continue
    else:
        by_size = {}
        for gi in gidx:
            by_size.setdefault(len(gi), []).append(gi)
        for _ in range(P):
            yp = y.copy()
            for _, blocks in by_size.items():
                order = rng.permutation(len(blocks))
                for src, dst in enumerate(order):
                    yp[blocks[dst]] = y[blocks[src]]
            try:
                null.append(cvr2(est, yp))
            except Exception:
                continue
    return float(np.mean(null)), float(np.percentile(null, 95))


print(f"=== {D}  (n={len(recs)}, groups={len(set(grp))}, {'GroupKFold' if has_groups else 'KFold'}) ===")
for tgt_name, y in [("content_c", cc), ("action_std", astd)]:
    print(f"\n[{tgt_name}]")
    best_est, best_r2 = None, -9
    for pname, est in PROBES.items():
        r2 = cvr2(est, y)
        if r2 > best_r2:
            best_r2, best_est, best_name = r2, est, pname
        print(f"  {pname:16s} R2={r2:+.3f}")
    # bootstrap CI + permutation null only for the load-bearing target (action_std);
    # content is trivially ~1.0 so we report a cheap null for reference only.
    if tgt_name == "action_std":
        lo, hi = boot_ci(best_est, y)
        nmean, n95 = perm_null(best_est, y, scheme="between")
        print(f"  -> ceiling={best_name} R2={best_r2:+.3f}  95%CI[{lo:+.3f},{hi:+.3f}]  "
              f"perm-null(between-group) mean={nmean:+.3f} (95pct {n95:+.3f})", flush=True)
        verdict = "lower bound exceeds reference" if lo > n95 else "lower bound falls short of reference"
        print(f"  -> {tgt_name}: {verdict}", flush=True)
    else:
        nmean, n95 = perm_null(best_est, y, P=30, scheme="within")
        print(f"  -> ceiling={best_name} R2={best_r2:+.3f}  perm-null(within-group) mean={nmean:+.3f} "
              f"(95pct {n95:+.3f})  [content: bootstrap skipped]", flush=True)
