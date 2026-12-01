"""Check frame-grouped and leave-one-episode-out scores on two multi-episode runs.

The matched Ridge and random forest probes use scaling and PCA fit on the
training folds. The separate permutation script also evaluates GR-1.
"""


from output import result_directory
import json, os
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_predict, GroupKFold, LeaveOneGroupOut
from sklearn.metrics import r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")

def load(d):
    r = [json.loads(l) for l in open(os.path.join(DATA, "features", d, "records.jsonl"))]
    X = np.stack([np.load(os.path.join(DATA, "features", d, "phi", x["id"] + ".npy")).astype(np.float32) for x in r])
    return r, X

def probes(npc=30):
    # scaler+PCA inside the pipeline -> fit within each training fold (no leakage)
    return [make_pipeline(StandardScaler(), PCA(n_components=npc, random_state=42), Ridge(alpha=10.0)),
            make_pipeline(StandardScaler(), PCA(n_components=npc, random_state=42),
                          RandomForestRegressor(200, random_state=42, n_jobs=8))]

out = {}
for d in ["unc_probe_molmoact_XL", "unc_probe_pi0_XL"]:
    r, X = load(d)
    eps = np.array([x.get("episode", x["id"].split("_")[0]) for x in r])
    fr = np.array([x["frame_idx"] for x in r]); cc = np.array([x["corrupt"] for x in r])
    astd = np.array([x["action_std_mean"] for x in r])
    out[d] = {"n": len(r), "episodes": sorted(set(map(str, eps)))}
    for name, y in [("content", cc), ("selfunc", astd)]:
        r2f = max(r2_score(y, cross_val_predict(m, X, y, groups=fr, cv=GroupKFold(5))) for m in probes())
        r2e = max(r2_score(y, cross_val_predict(m, X, y, groups=eps, cv=LeaveOneGroupOut())) for m in probes())
        out[d][name] = {"frameCV": round(float(r2f), 3), "episodeCV": round(float(r2e), 3)}
        print(f"{d} {name}: frameCV={r2f:+.3f}  episodeCV={r2e:+.3f}", flush=True)

json.dump(out, open(result_directory() / "episode_cv_results.json", "w"), indent=1)
print("saved -> recomputed episode_cv_results.json")
