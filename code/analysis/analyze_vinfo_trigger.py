"""Frame-grouped handoff readouts and detection metrics for Tables 1 and 2.

The targets are corruption level, spread, and drift at nonzero corruption.
The estimator uses out-of-fold scores. Detection reports AUROC and the
best observed true-positive rate at a false-positive rate of at most 10%.

Usage: python code/analysis/analyze_vinfo_trigger.py data/features/unc_probe_*_XL
"""

from output import result_directory
import os, sys, json
RESULTS = result_directory()
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, GroupKFold
from sklearn.metrics import r2_score, roc_auc_score, roc_curve

def load(d):
    recs = [json.loads(l) for l in open(os.path.join(d, "records.jsonl"))]
    X = np.stack([np.load(os.path.join(d, "phi", r["id"] + ".npy")).astype(np.float32) for r in recs])
    return recs, X

def oof(est, X, y, groups):
    cv = GroupKFold(min(5, len(set(groups))))
    return cross_val_predict(est, X, y, groups=groups, cv=cv)

def best_oof(X, y, groups):
    npc = min(30, X.shape[0] - 5, X.shape[1])
    cands = [make_pipeline(StandardScaler(), PCA(npc, random_state=0), Ridge(alpha=10.0)),
             make_pipeline(StandardScaler(), PCA(npc, random_state=0),
                           RandomForestRegressor(150, max_depth=8, random_state=0, n_jobs=1))]
    preds = [oof(e, X, y, groups) for e in cands]
    r2s = [r2_score(y, p) for p in preds]
    i = int(np.argmax(r2s))
    return preds[i], r2s[i]

def tpr_at_fpr(ytrue, score, fpr_max=0.1):
    fpr, tpr, _ = roc_curve(ytrue, score)
    return float(np.max(tpr[fpr <= fpr_max])) if np.any(fpr <= fpr_max) else 0.0

results = {}
for d in sys.argv[1:]:
    name = os.path.basename(d.rstrip("/"))
    recs, X = load(d)
    fr = np.array([r.get("frame_idx", r.get("variant", i)) for i, r in enumerate(recs)])
    cc = np.array([r["corrupt"] for r in recs])
    astd = np.array([r["action_std_mean"] for r in recs])
    grp = fr
    out = {"n": len(recs)}

    pc, r2c = best_oof(X, cc, grp)
    _, r2a = best_oof(X, astd, grp)
    out["vinfo_nats"] = {"content_R2": round(r2c, 3), "self_unc_R2": round(r2a, 3)}

    # Degraded-input detection (c >= 0.5).
    ytrig = (cc >= 0.5).astype(int)
    est_score = pc                                  # OOF phi->c prediction (leakage-controlled)
    out["trigger_degraded"] = {
        "auroc_spread": round(roc_auc_score(ytrig, astd), 3),
        "auroc_estimator": round(roc_auc_score(ytrig, est_score), 3),
        "tpr@0.1fpr_spread": round(tpr_at_fpr(ytrig, astd), 3),
        "tpr@0.1fpr_estimator": round(tpr_at_fpr(ytrig, est_score), 3)}

    # High-drift detection uses nonzero levels with a stored mean action.
    has_act = os.path.exists(os.path.join(d, "phi", recs[0]["id"] + "_act.npy"))
    if has_act:
        acts = {r["id"]: np.load(os.path.join(d, "phi", r["id"] + "_act.npy")).astype(np.float32) for r in recs}
        base = {}
        for r in recs:
            if r["corrupt"] == 0.0:
                base[r["frame_idx"]] = acts[r["id"]]
        drift = np.array([float(np.linalg.norm(acts[r["id"]] - base[r["frame_idx"]])) for r in recs])
        m = cc > 0                                   # exclude the trivially-zero c=0 anchor
        pdrift, r2d = best_oof(X[m], drift[m], grp[m])
        yhigh = (drift[m] > np.median(drift[m])).astype(int)
        out["trigger_higherror"] = {
            "drift_probe_R2": round(r2d, 3),
            "auroc_spread": round(roc_auc_score(yhigh, astd[m]), 3),
            "auroc_estimator": round(roc_auc_score(yhigh, pdrift), 3),
            "tpr@0.1fpr_spread": round(tpr_at_fpr(yhigh, astd[m]), 3),
            "tpr@0.1fpr_estimator": round(tpr_at_fpr(yhigh, pdrift), 3),
            "corr_spread_drift": round(float(np.corrcoef(astd[m], drift[m])[0, 1]), 3)}
    results[name] = out
    print(f"=== {name} ===")
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(RESULTS, f"vinfo_trigger_{name}.json"), "w"), indent=2)

json.dump(results, open(os.path.join(RESULTS, "vinfo_trigger_results.json"), "w"), indent=2)
print("saved -> recomputed vinfo_trigger_results.json")
