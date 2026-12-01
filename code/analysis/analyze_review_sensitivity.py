"""Post hoc spread and clean-handoff checks using stored records only.

Usage: python code/analysis/analyze_review_sensitivity.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from folds import stable_folds
from output import result_directory


DATA = Path(__file__).resolve().parents[2] / "data"
RUNS = ("n15_gr1", "n15_droid", "n17", "molmoact", "pi0")
LEVELS = np.arange(5) / 4
BOOTSTRAPS = 10_000
SEED = 20261124


def interval(samples: np.ndarray) -> list[float]:
    return np.percentile(samples, [2.5, 97.5]).tolist()


def slope_and_monotonicity(spread: np.ndarray, indices: np.ndarray) -> dict:
    # Balanced severity levels. Averaging the per-frame slopes gives the
    # same slope as fitting once to the five level means.
    centered = LEVELS - LEVELS.mean()
    slopes = spread @ centered / (centered @ centered)
    boot_means = spread[indices].mean(axis=1)
    boot_slope = slopes[indices].mean(axis=1) / spread[indices, 0].std(axis=1, ddof=1)
    boot_steps = np.diff(boot_means, axis=1)
    return {
        "slope_per_clean_sd": float(slopes.mean() / spread[:, 0].std(ddof=1)),
        "slope_ci": interval(boot_slope),
        "strict_monotone_fraction": float(np.mean(np.all(boot_steps > 0, axis=1))),
        "adjacent_differences": np.diff(spread.mean(axis=0)).tolist(),
        "adjacent_differences_ci": np.percentile(boot_steps, [2.5, 97.5], axis=0).T.tolist(),
    }


def bootstrap_macro_auc(scores: np.ndarray, labels: np.ndarray, indices: np.ndarray) -> list[float]:
    # The same frames are sampled in all four strata. Labels use the observed
    # level medians and are held fixed in the bootstrap.
    bootstrap = np.empty(len(indices))
    for start in range(0, len(indices), 250):
        stop = min(start + 250, len(indices))
        group = indices[start:stop]
        ranks = rankdata(scores[group], axis=1)
        included = labels[group]
        positive = included.sum(axis=1)
        assert np.all((positive > 0) & (positive < len(labels)))
        auc = ((ranks * included).sum(axis=1) - positive * (positive + 1) / 2) / (
            positive * (len(labels) - positive)
        )
        bootstrap[start:stop] = auc.mean(axis=1)
    return interval(bootstrap)


def clean_handoff_distance(features: np.ndarray) -> np.ndarray:
    """Clean-only training, with all variants of each test frame held out."""
    n, levels, dimension = features.shape
    distances = np.empty((n, levels))
    for train, test in stable_folds(np.arange(n)).split():
        clean = features[train, 0]
        pca = PCA(30, svd_solver="randomized", random_state=0).fit(clean)
        model = LedoitWolf().fit(pca.transform(clean))
        held_out = pca.transform(features[test].reshape(-1, dimension))
        distances[test] = model.mahalanobis(held_out).reshape(len(test), levels)
    return distances


def summarize_auc(scores: np.ndarray, drift: np.ndarray, indices: np.ndarray) -> dict:
    corrupted = scores[:, 1:]
    labels = drift > np.median(drift, axis=0)
    by_level = [roc_auc_score(y, s) for y, s in zip(labels.T, corrupted.T)]
    return {
        "pooled": roc_auc_score((drift > np.median(drift)).ravel(), corrupted.ravel()),
        "by_level": by_level,
        "macro": float(np.mean(by_level)),
        "macro_ci": bootstrap_macro_auc(corrupted, labels, indices),
    }


def analyze_run(run: str) -> dict:
    directory = DATA / "features" / f"unc_probe_{run}_XL"
    records = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
    records.sort(key=lambda r: (r["frame_idx"], r["corrupt"]))
    n = len(records) // len(LEVELS)
    frame = np.array([r["frame_idx"] for r in records]).reshape(n, -1)
    levels = np.array([r["corrupt"] for r in records]).reshape(n, -1)
    assert np.all(frame == frame[:, :1]) and len(np.unique(frame)) == n
    assert np.all(levels == LEVELS)

    spread = np.array([r["action_std_mean"] for r in records]).reshape(n, -1)
    actions = np.stack([np.load(directory / "phi" / (r["id"] + "_act.npy")) for r in records])
    actions = actions.astype(np.float32).reshape(n, len(LEVELS), -1)
    drift = np.linalg.norm(actions[:, 1:] - actions[:, :1], axis=-1)
    features = np.stack([np.load(directory / "phi" / (r["id"] + ".npy")) for r in records])
    features = features.astype(np.float32).reshape(n, len(LEVELS), -1)
    draws = np.random.default_rng(SEED).integers(n, size=(BOOTSTRAPS, n))
    distance = clean_handoff_distance(features)
    return {
        "frames": n,
        "action_coordinates": actions.shape[-1],
        "trend": slope_and_monotonicity(spread, draws),
        "spread_auroc": summarize_auc(spread, drift, draws),
        "distance_auroc": summarize_auc(distance, drift, draws),
        "distance_degraded_auroc": roc_auc_score((levels >= 0.5).ravel(), distance.ravel()),
    }


if __name__ == "__main__":
    result = {"bootstrap_resamples": BOOTSTRAPS, "seed": SEED,
              "runs": {run: analyze_run(run) for run in RUNS}}
    path = result_directory() / "review_sensitivity.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print("saved", path)
