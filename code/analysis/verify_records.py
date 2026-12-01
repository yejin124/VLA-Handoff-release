"""Recompute main direct-spread checks and Supplementary Table S4 from stored records."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from analyze_silentfail import RECORDS as ROLLOUTS, summarize


DATA = Path(__file__).resolve().parents[2] / "data"
LEVELS = np.arange(5) / 4
BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 20261123


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def fixed_cutoff_interval(spread: np.ndarray, labels: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    frames, levels = spread.shape
    draws = rng.integers(frames, size=(BOOTSTRAP_DRAWS, frames))
    aucs = []
    for batch in np.array_split(draws, 40):
        scores = spread[batch].reshape(-1, frames * levels)
        targets = labels[batch].reshape(scores.shape)
        positive = targets.sum(axis=1)
        negative = targets.shape[1] - positive
        ranks = rankdata(scores, axis=1)
        aucs.extend(((ranks * targets).sum(axis=1) - positive * (positive + 1) / 2) / (positive * negative))
    return np.percentile(aucs, [2.5, 97.5])


def verify_run(run: str, expected: dict) -> None:
    path = DATA / "features" / f"unc_probe_{run}"
    records = sorted(read_rows(path / "records.jsonl"), key=lambda r: (r["frame_idx"], r["corrupt"]))
    count = len(records)
    assert count == expected["records"], run
    frames = expected["frames"]
    order = np.array([r["frame_idx"] for r in records]).reshape(frames, 5)
    np.testing.assert_array_equal(order, np.repeat(order[:, :1], 5, axis=1))
    assert len(np.unique(order)) == frames, run
    np.testing.assert_array_equal(
        np.array([r["corrupt"] for r in records]).reshape(frames, 5), np.tile(LEVELS, (frames, 1))
    )
    spread = np.array([r["action_std_mean"] for r in records]).reshape(frames, 5)
    means = spread.mean(axis=0)
    np.testing.assert_allclose(means, expected["level_means"], atol=1e-10, rtol=0)
    assert bool(np.all(np.diff(means) > 0)) == expected["U1_strict_monotone"], run
    np.testing.assert_allclose(
        (means[-1] - means[0]) / spread[:, 0].std(ddof=1), expected["U1_rise_over_clean_sample_SD"]
    )
    vectors = np.stack([np.load(path / "phi" / f"{r['id']}_act.npy") for r in records])
    vectors = vectors.astype(np.float32).reshape(frames, 5, expected["action_dimension"])
    drift = np.linalg.norm(vectors[:, 1:] - vectors[:, :1], axis=-1)
    high_drift = drift > np.median(drift)
    score = spread[:, 1:]
    auc = roc_auc_score(high_drift.ravel(), score.ravel())
    np.testing.assert_allclose(auc, expected["U2_AUROC"], atol=1e-9, rtol=0)
    interval = fixed_cutoff_interval(score, high_drift)
    np.testing.assert_allclose(interval, expected["independent_frame_bootstrap_95CI"], atol=1e-9, rtol=0)
    print(f"{run}: {count:4d} records, high-drift AUROC {auc:.3f}, interval [{interval[0]:.3f}, {interval[1]:.3f}]")


def verify_seeded(run: str, expected: dict) -> None:
    path = DATA / "seeded_samples" / f"reliability_seeded_{run}"
    records = read_rows(path / "records.jsonl")
    assert len(records) == expected["records"], run
    samples = np.stack([np.load(path / "samples" / f"{r['id']}.npy") for r in records]).astype(np.float64)
    assert samples.shape[1] == 32, run
    spread = samples.std(axis=1).mean(axis=1)
    # Stored per-record spreads were produced in float32. Recompute in float64.
    np.testing.assert_allclose(spread, [row["action_std_mean_J32"] for row in records], rtol=5e-7, atol=1e-10)
    for count, expected_corr in expected["split_half_correlations"].items():
        n = int(count)
        first = samples[:, :n].std(axis=1).mean(axis=1)
        second = samples[:, n:2*n].std(axis=1).mean(axis=1)
        np.testing.assert_allclose(np.corrcoef(first, second)[0, 1], expected_corr, atol=1e-7, rtol=0)
    print(f"{run}: verified spread and repeatability for {len(records)} seeded records")


def main() -> None:
    expected = json.loads((DATA / "results/record_checks.json").read_text())
    for run, result in expected["checks"].items():
        verify_run(run, result)
    for run, result in expected["seeded_sample_recomputation"].items():
        verify_seeded(run, result)
    rollouts = summarize(json.loads(ROLLOUTS.read_text()))
    for key, reference in expected["closed_loop"].items():
        if isinstance(reference, dict):
            assert rollouts[key] == reference, key
        else:
            np.testing.assert_allclose(rollouts[key], reference, atol=1e-9, rtol=0)
    print(f"MolmoAct2: {rollouts['episodes']} completed episodes, AUROC {rollouts['AUROC_at_half']:.3f} at c=0.5")


if __name__ == "__main__":
    main()
