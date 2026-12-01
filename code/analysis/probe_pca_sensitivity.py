"""Ridge readouts at different PCA widths for Supplementary Section S2.

Compare 30, 100, and 300 components and the full pooled handoff features.
Standardization and PCA are fitted inside frame-grouped training folds.
Folds are the stored assignment of the reported tables (see folds.py).
Output columns: content = corruption level, self-unc = sampling spread.

Usage: python code/analysis/probe_pca_sensitivity.py [run_dir ...]
"""
import json
import os
import sys

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from folds import reported_folds
from output import result_directory

WIDTHS = [30, 100, 300, None]          # None = no PCA, full dimensionality


def probe(X: np.ndarray, y: np.ndarray, cv, npc) -> float:
    steps = [StandardScaler()]
    if npc is not None:
        steps.append(PCA(n_components=min(npc, X.shape[1], X.shape[0] - 5),
                         random_state=0))
    steps.append(Ridge(alpha=10.0))
    pred = cross_val_predict(make_pipeline(*steps), X, y, cv=cv)
    return float(r2_score(y, pred))


def main() -> None:
    dirs = sys.argv[1:] or [
        "data/features/unc_probe_n15_gr1_XL", "data/features/unc_probe_n15_droid_XL",
        "data/features/unc_probe_n17_XL", "data/features/unc_probe_molmoact_XL",
        "data/features/unc_probe_pi0_XL"]
    out = {}
    for d in dirs:
        recs = [json.loads(l) for l in open(os.path.join(d, "records.jsonl"))]
        recs.sort(key=lambda r: (r["frame_idx"], r["corrupt"]))
        X = np.stack([np.load(os.path.join(d, "phi", r["id"] + ".npy")).astype(np.float32)
                      for r in recs])
        y = np.array([r["action_std_mean"] for r in recs])
        c = np.array([r["corrupt"] for r in recs])
        cv = reported_folds(d, [r["frame_idx"] for r in recs])
        name = os.path.basename(d.rstrip("/"))
        out[name] = {"dim": int(X.shape[1]), "n": len(recs)}
        print(f"\n=== {name}  n={len(recs)}  phi dim={X.shape[1]} ===", flush=True)
        print(f"{'components':>12s} {'content':>9s} {'self-unc':>9s}", flush=True)
        for w in WIDTHS:
            lab = "full" if w is None else str(w)
            rc, rs = probe(X, c, cv, w), probe(X, y, cv, w)
            out[name][lab] = {"content": round(rc, 4), "self_unc": round(rs, 4)}
            print(f"{lab:>12s} {rc:9.4f} {rs:9.4f}", flush=True)
    json.dump(out, open(result_directory() / "pca_sensitivity.json", "w"), indent=2)
    print("\nsaved -> recomputed pca_sensitivity.json")


if __name__ == "__main__":
    main()
