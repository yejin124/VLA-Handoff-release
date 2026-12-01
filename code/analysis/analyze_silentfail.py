"""Summarize the 300 recorded MolmoAct2 episodes for the closed-loop analysis."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score


RECORDS = Path(__file__).resolve().parents[2] / "data/closed_loop/e_silentfail_libero/records.json"


def summarize(records: list[dict]) -> dict:
    levels = sorted({row["c"] for row in records})
    by_level = {c: [row for row in records if row["c"] == c] for c in levels}
    moderate = by_level[0.5]
    failed = [row["spread_mean"] for row in moderate if not row["success"]]
    succeeded = [row["spread_mean"] for row in moderate if row["success"]]
    spread = [row["spread_mean"] for row in records]
    lengths = [row["steps"] for row in records]
    return {
        "episodes": len(records),
        "failures": sum(not row["success"] for row in records),
        "success_by_level": {str(c): float(np.mean([row["success"] for row in rows]))
                             for c, rows in by_level.items()},
        "AUROC_at_half": roc_auc_score([not row["success"] for row in moderate],
                                      [row["spread_mean"] for row in moderate]),
        "mean_spread_at_half": {"failures": float(np.mean(failed)), "successes": float(np.mean(succeeded))},
        "pooled_AUROC": roc_auc_score([not row["success"] for row in records], spread),
        "Mann_Whitney_one_sided_p": float(mannwhitneyu(failed, succeeded, alternative="greater").pvalue),
        "spread_length_rho": float(spearmanr(lengths, spread).statistic),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="?", default=RECORDS)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.records.read_text())), indent=2))
