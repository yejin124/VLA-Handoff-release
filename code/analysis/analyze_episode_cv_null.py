"""Permutation null for the episode-held-out self-uncertainty probe (usability test U3).

analyze_episode_cv.py reports the leave-one-episode-out R^2 of the self-uncertainty
(action std) probe for the multi-episode runs, but no chance level for it. This
script adds one, using the same null as the frame-level rigor table: each source
frame's five-level label block is moved intact to another frame, which keeps the
dependence of the spread on corruption level and breaks the frame-to-label
correspondence. The probe (best of Ridge / random forest on a PCA-30 front end fit
inside each training fold) is then scored by leave-one-episode-out CV, exactly as
for the observed labels.

N1.5-gr1 records store frame indices only. Its frames are linspace-sampled over the whole
GR-1 demonstration set (demo_data/robot_sim.PickNPlace in Isaac-GR00T, n1.5-release), so
episode membership is recovered from that dataset's published episode lengths.

Stored features only, no model runs. Writes ../../data/results/episode_cv_null.json.
Run: env -u LD_LIBRARY_PATH python analyze_episode_cv_null.py [n_permutations]
"""

from output import result_directory
import json, os, sys
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold, cross_val_predict
from sklearn.metrics import r2_score

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "data")
P = int(sys.argv[1]) if len(sys.argv) > 1 else 200
# meta/episodes.jsonl of robot_sim.PickNPlace: five episodes, 2096 frames in total
GR1_EPISODE_ENDS = np.cumsum([416, 470, 470, 412, 328])


def episode_of(x):
    return x["episode"] if "episode" in x else int(np.searchsorted(GR1_EPISODE_ENDS, x["frame_idx"], side="right"))


def load(d):
    r = [json.loads(l) for l in open(os.path.join(DATA, "features", d, "records.jsonl"))]
    X = np.stack([np.load(os.path.join(DATA, "features", d, "phi", x["id"] + ".npy")).astype(np.float32) for x in r])
    return r, X


def fold_features(X, eps, npc=30):
    """Scaler + PCA fit on each training fold, applied to its held-out episode. These depend on
    X only, so they are computed once and reused for the observed labels and every permutation
    (identical to refitting the whole pipeline each time, and far cheaper)."""
    folds = []
    for tr, te in LeaveOneGroupOut().split(X, groups=eps):
        front = make_pipeline(StandardScaler(), PCA(n_components=npc, random_state=42)).fit(X[tr])
        folds.append((tr, te, front.transform(X[tr]), front.transform(X[te])))
    return folds


def episode_r2(folds, y):
    best = -np.inf
    for make in (lambda: Ridge(alpha=10.0), lambda: RandomForestRegressor(200, random_state=42, n_jobs=8)):
        pred = np.empty_like(y)
        for tr, te, Ztr, Zte in folds:
            pred[te] = make().fit(Ztr, y[tr]).predict(Zte)
        best = max(best, float(r2_score(y, pred)))
    return best


out = {"n_permutations": P, "null": "each frame's five-level label block moved intact to another frame",
       "cv": "leave-one-episode-out, best of Ridge / random forest, PCA-30 fit inside folds"}
for d in ["unc_probe_n15_gr1_XL", "unc_probe_molmoact_XL", "unc_probe_pi0_XL"]:
    r, X = load(d)
    eps = np.array([episode_of(x) for x in r])
    assert d != "unc_probe_n15_gr1_XL" or max(x["frame_idx"] for x in r) == GR1_EPISODE_ENDS[-1] - 1
    key = np.array([f"{e}_{x['frame_idx']}" for e, x in zip(eps, r)])
    cc = np.array([x["corrupt"] for x in r])
    y = np.array([x["action_std_mean"] for x in r])
    order = np.lexsort((cc, key))                      # rows grouped by frame, sorted by level inside
    blocks = [order[i:i + 5] for i in range(0, len(order), 5)]
    assert all(len(set(key[b])) == 1 and len(b) == 5 for b in blocks)
    folds = fold_features(X, eps)
    obs = episode_r2(folds, y)
    # same probes under frame-grouped validation, so the split is the only difference
    frame_r2 = max(float(r2_score(y, cross_val_predict(
        make_pipeline(StandardScaler(), PCA(n_components=30, random_state=42), m), X, y, groups=np.array([x["frame_idx"] for x in r]), cv=GroupKFold(5))))   # grouping of analyze_episode_cv.py
        for m in (Ridge(alpha=10.0), RandomForestRegressor(200, random_state=42, n_jobs=8)))
    rng = np.random.RandomState(0)
    null = []
    for _ in range(P):
        yp = y.copy()
        perm = rng.permutation(len(blocks))
        for src, dst in enumerate(perm):
            yp[blocks[dst]] = y[blocks[src]]
        null.append(episode_r2(folds, yp))
    null = np.array(null)
    out[d] = {"n": len(r), "frames": len(blocks), "episodes": int(len(set(eps))),
              "episodeCV_selfunc": round(obs, 4), "episodeCV_content": round(episode_r2(folds, cc), 4),
              "frameCV_selfunc": round(frame_r2, 4),
              "null_mean": round(float(null.mean()), 4), "null_p95": round(float(np.percentile(null, 95)), 4),
              "null_max": round(float(null.max()), 4),
              "p_value": round(float((1 + np.sum(null >= obs)) / (1 + P)), 4)}
    print(d, out[d], flush=True)
json.dump(out, open(result_directory() / "episode_cv_null.json", "w"), indent=1)
print("saved -> recomputed episode_cv_null.json")
