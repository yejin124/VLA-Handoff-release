"""Refit the raw-pixel baseline on the six stored grayscale statistics."""

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from folds import stable_folds
from output import result_directory

DATA = Path(__file__).resolve().parents[2] / "data/pixel_statistics"
DATASETS = (
    ("droid", "pi0.5 (DROID)"),
    ("libero", "MolmoAct2 (LIBERO)"),
)


def main() -> None:
    results = {}
    for file, name in DATASETS:
        with np.load(DATA / f"{file}.npz", allow_pickle=False) as records:
            features, labels, groups = (records[key] for key in ("features", "labels", "groups"))
        classifier = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        probability = cross_val_predict(classifier, features, labels, cv=stable_folds(groups),
                                        method="predict_proba")[:, 1]
        auc = roc_auc_score(labels, probability)
        results[name] = {"n": len(labels), "raw_pixel_AUROC_degraded": round(float(auc), 3)}
        print(f"{name}: raw-pixel AUROC = {auc:.3f} (n={len(labels)})")
    (result_directory() / "raw_pixel_baseline.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
