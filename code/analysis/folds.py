"""Frame-grouped cross-validation folds that are the same on every machine.

scikit-learn's GroupKFold spreads equal-sized groups over the folds in the
order returned by an unstable np.argsort. The order among ties depends on the
NumPy release and on the CPU's instruction set, so the same command can score
different folds on two machines. Every script therefore takes its folds from
one of the two functions below.

reported_folds  the frame-to-fold assignment behind Tables 1, 3, and S1 and the
                PCA-width check, stored as frame_folds.json in each run directory.
                The file also holds the folds of the 100 bootstrap resamples
                behind the Table S1 intervals.
stable_folds    GroupKFold's balancing rule with tied groups taken in sorted
                order. This equals GroupKFold under NumPy 2.3.3 on x86 CPUs
                with AVX2, the environment of the later checks.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.model_selection import PredefinedSplit


def stable_folds(groups, n_splits: int = 5) -> PredefinedSplit:
    """Assign whole groups to folds, largest first, each to the lightest fold."""
    unique, inverse = np.unique(np.asarray(groups), return_inverse=True)
    if n_splits > len(unique):
        raise ValueError(f"{n_splits} folds requested for {len(unique)} groups")
    sizes = np.bincount(inverse)
    fold_sizes = np.zeros(n_splits)
    fold_of_group = np.empty(len(unique), dtype=int)
    for group in np.argsort(sizes, kind="stable")[::-1]:
        lightest = int(np.argmin(fold_sizes))
        fold_sizes[lightest] += sizes[group]
        fold_of_group[group] = lightest
    return PredefinedSplit(fold_of_group[inverse])


@lru_cache
def _stored(run_directory: Path) -> dict:
    return json.loads((run_directory / "frame_folds.json").read_text())


def reported_folds(run_directory, frames, resample=None) -> PredefinedSplit:
    """Folds of the reported tables for the given per-record frame indices.

    resample=b selects the b-th bootstrap resample of analyze_rigor.py. Its folds
    are stored per distinct frame of that resample, in ascending frame order.
    """
    stored = _stored(Path(run_directory))
    if resample is None:
        fold_of_frame = dict(zip(stored["frame_idx"], stored["fold"]))
        return PredefinedSplit([fold_of_frame[int(frame)] for frame in frames])
    distinct, inverse = np.unique(frames, return_inverse=True)
    folds = np.asarray(stored["bootstrap_folds"][resample])
    if len(folds) != len(distinct):
        raise ValueError(f"resample {resample} has {len(distinct)} distinct frames, stored folds cover {len(folds)}")
    return PredefinedSplit(folds[inverse])


def _self_check() -> None:
    from sklearn.model_selection import GroupKFold

    # Unequal group sizes have no ties, so GroupKFold is unambiguous there.
    groups = np.repeat(np.arange(12), np.arange(1, 13))
    ours = [test.tolist() for _, test in stable_folds(groups, 4).split()]
    theirs = [test.tolist() for _, test in GroupKFold(4).split(groups, groups=groups)]
    assert ours == theirs
    # Tied sizes: later groups are placed first, and no group is split.
    tied = np.repeat(np.arange(7), 5)
    fold = stable_folds(tied, 5).test_fold
    assert fold[::5].tolist() == [1, 0, 4, 3, 2, 1, 0]
    assert all(len(set(fold[tied == g])) == 1 for g in range(7))
    data = Path(__file__).resolve().parents[2] / "data/features"
    for run in sorted(data.glob("unc_probe_*_XL")):
        records = [json.loads(line) for line in (run / "records.jsonl").read_text().splitlines()]
        frames = np.array([r["frame_idx"] for r in records])
        fold = reported_folds(run, frames).test_fold
        assert all(len(set(fold[frames == f])) == 1 for f in np.unique(frames)), run.name
        sizes = np.bincount(fold) // 5
        assert len(sizes) == 5 and sizes.max() - sizes.min() <= 1, run.name
    print("fold checks passed")


if __name__ == "__main__":
    _self_check()
