"""Post hoc scaling and probe-selection checks using stored records only.

Folds follow the stable rule in folds.py, which is the assignment these checks were run with.

Usage: python code/analysis/analyze_review_normalization.py
"""
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from folds import stable_folds
from output import result_directory


DATA = Path(__file__).resolve().parents[2] / "data"
RUNS = ("n15_gr1", "n15_droid", "n17", "molmoact", "pi0")
LEVELS = np.arange(5) / 4


def high_drift_labels(drift: np.ndarray) -> np.ndarray:
    return (drift > np.median(drift)).ravel()


def pooled_auc(score: np.ndarray, drift: np.ndarray) -> float:
    # U2 uses only corrupted records.
    return float(roc_auc_score(high_drift_labels(drift), score.ravel()))


def load_run(run: str):
    directory = DATA / "features" / f"unc_probe_{run}_XL"
    records = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
    records.sort(key=lambda r: (r["frame_idx"], r["corrupt"]))
    n = len(records) // len(LEVELS)
    frame_ids = np.array([r["frame_idx"] for r in records]).reshape(n, len(LEVELS))
    levels = np.array([r["corrupt"] for r in records]).reshape(n, len(LEVELS))
    assert np.all(frame_ids == frame_ids[:, :1]) and len(np.unique(frame_ids)) == n
    assert np.all(levels == LEVELS)
    spread = np.array([r["action_std_mean"] for r in records]).reshape(n, -1)
    actions = np.stack([np.load(directory / "phi" / (r["id"] + "_act.npy")) for r in records])
    return directory, records, spread, actions.astype(np.float32).reshape(n, len(LEVELS), -1)


def drift_scaling(spread: np.ndarray, actions: np.ndarray) -> dict:
    """U2 with the drift rescaled; the spread score is unchanged."""
    difference = actions[:, 1:] - actions[:, :1]
    raw = np.linalg.norm(difference, axis=-1)
    relative = raw / np.linalg.norm(actions[:, 0], axis=-1, keepdims=True)
    clean_sd = actions[:, 0].std(axis=0, ddof=1)  # per coordinate, across source frames
    assert np.all(clean_sd > 0)
    standardized = np.linalg.norm(difference / clean_sd, axis=-1)
    corrupted = spread[:, 1:]
    return {
        "coordinate_sd_max_over_min": float(clean_sd.max() / clean_sd.min()),
        "auroc_raw": pooled_auc(corrupted, raw),
        "auroc_relative_to_clean_norm": pooled_auc(corrupted, relative),
        "auroc_coordinate_standardized": pooled_auc(corrupted, standardized),
    }


def sensitivity(spread: np.ndarray) -> dict:
    means = spread.mean(axis=0)
    return {
        "level_means": means.tolist(),
        "strictly_increasing": bool(np.all(np.diff(means) > 0)),
        "rise_over_clean_sd": float((means[-1] - means[0]) / spread[:, 0].std(ddof=1)),
    }


def sampled_high_drift_auc(draws: np.ndarray) -> float:
    means = draws.mean(axis=2)
    drift = np.linalg.norm(means[:, 1:] - means[:, :1], axis=-1)
    spread = draws[:, 1:].std(axis=2).mean(axis=-1)
    return pooled_auc(spread, drift)


def spread_scaling(name: str) -> dict:
    """U1 with per-coordinate rescaling; needs the individual draws (J=32 subsets)."""
    directory = DATA / "seeded_samples" / f"reliability_seeded_{name}"
    records = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
    records.sort(key=lambda r: (r.get("episode", 0), r["frame"], r["corrupt"]))
    n = len(records) // len(LEVELS)
    assert all(records[i * 5 + k]["corrupt"] == LEVELS[k] and records[i * 5 + k]["frame"] == records[i * 5]["frame"]
               for i in range(n) for k in range(5))
    draws = np.stack([np.load(directory / "samples" / (r["id"] + ".npy")) for r in records])
    draws = draws.astype(np.float64).reshape(n, len(LEVELS), draws.shape[1], -1)
    sd = draws.std(axis=2)  # divisor J, as in Eq. (1)
    clean_sd = sd[:, 0].mean(axis=0)
    clean_magnitude = np.abs(draws.mean(axis=2)[:, 0]).mean(axis=0)
    assert np.all(clean_sd > 0) and np.all(clean_magnitude > 0)
    return {
        "frames": n,
        "coordinates": int(draws.shape[-1]),
        "clean_sd_max_over_min": float(clean_sd.max() / clean_sd.min()),
        "raw": sensitivity(sd.mean(axis=-1)),
        "divided_by_clean_sd": sensitivity((sd / clean_sd).mean(axis=-1)),
        "divided_by_clean_magnitude": sensitivity((sd / clean_magnitude).mean(axis=-1)),
        "u2_by_draw_budget": {
            str(budget): [sampled_high_drift_auc(block) for block in np.split(draws, 32 // budget, axis=2)]
            for budget in (8, 16, 32)
        },
    }


def probes() -> dict:
    return {
        "ridge": make_pipeline(StandardScaler(), PCA(30, random_state=0), Ridge(alpha=10.0)),
        "rf": make_pipeline(StandardScaler(), PCA(30, random_state=0),
                            RandomForestRegressor(150, max_depth=8, random_state=0, n_jobs=8)),
    }


def nested_selection(features: np.ndarray, target: np.ndarray, groups: np.ndarray,
                     detection_labels: np.ndarray | None = None) -> dict:
    """Compare selecting Ridge/RF on the reported folds with selecting it inside each training fold."""
    outer = stable_folds(groups)
    predictions = {name: cross_val_predict(model, features, target, cv=outer)
                   for name, model in probes().items()}
    reported = {name: float(r2_score(target, values)) for name, values in predictions.items()}
    best_reported = max(reported, key=reported.get)
    prediction, chosen = np.empty(len(target)), []
    for train, test in outer.split():
        inner = {name: r2_score(target[train], cross_val_predict(model, features[train], target[train],
                                                                 cv=stable_folds(groups[train])))
                 for name, model in probes().items()}
        chosen.append(max(inner, key=inner.get))
        prediction[test] = probes()[chosen[-1]].fit(features[train], target[train]).predict(features[test])
    result = {"reported_folds": reported, "selected_on_reported_folds": reported[best_reported],
              "selected_within_training_folds": float(r2_score(target, prediction)), "inner_choices": chosen}
    if detection_labels is not None:
        result["auroc_selected_on_reported_folds"] = float(roc_auc_score(detection_labels, predictions[best_reported]))
        result["auroc_selected_within_training_folds"] = float(roc_auc_score(detection_labels, prediction))
    return result


def analyze_run(run: str) -> dict:
    directory, records, spread, actions = load_run(run)
    features = np.stack([np.load(directory / "phi" / (r["id"] + ".npy")) for r in records]).astype(np.float32)
    # All main-run frame indices are unique across episodes within a run.
    groups = np.array([r["frame_idx"] for r in records])
    corruption = np.array([r["corrupt"] for r in records])
    corrupted = corruption > 0
    drift = np.linalg.norm(actions - actions[:, :1], axis=-1).ravel()
    return {
        "frames": len(spread),
        "drift_scaling": drift_scaling(spread, actions),
        "nested_selection": {
            "corruption": nested_selection(features, corruption, groups, corruption >= 0.5),
            "spread": nested_selection(features, spread.ravel(), groups),
            "drift": nested_selection(features[corrupted], drift[corrupted], groups[corrupted],
                                      high_drift_labels(drift[corrupted])),
        },
    }


if __name__ == "__main__":
    result = {"runs": {run: analyze_run(run) for run in RUNS},
              "seeded_subsets": {name: spread_scaling(name) for name in ("molmoact", "n17")}}
    path = result_directory() / "review_normalization.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print("saved", path)
