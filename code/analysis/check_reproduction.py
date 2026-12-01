"""Compare recomputed outputs with the reference values shipped in data/.

Run the analysis scripts first (docs/REPRODUCING.md), then this script. It reads
whatever the output directory holds and reports, for each file, the largest
difference from its reference. Statistics computed directly from stored records
must agree to 1e-6. Probe refits may differ slightly between machines because
the PCA and forest fits depend on the linear-algebra build. Their limits are
0.01 for scores and 0.05 for true-positive rates and bootstrap or permutation
percentiles.

Usage: python code/analysis/check_reproduction.py
"""
import json
import sys
from pathlib import Path

from output import result_directory

DATA = Path(__file__).resolve().parents[2] / "data"
RUNS = ("n15_gr1", "n15_droid", "n17", "molmoact", "pi0")
LOOSE = ("tpr@", "ci95", "perm_null", "null_")          # percentile-like quantities of refits
DIRECT, REFIT = 1e-6, 0.01

# output file -> (reference file, key inside the reference, key inside the output, score limit)
PAIRS = {
    "review_sensitivity.json": ("results/review_sensitivity.json", None, None, DIRECT),
    "raw_pixel_baseline.json": ("results/raw_pixel_baseline.json", None, None, DIRECT),
    "pca_sensitivity.json": ("results/pca_sensitivity.json", None, None, REFIT),
    "episode_cv_null.json": ("results/episode_cv_null.json", None, None, REFIT),
    "review_normalization.json": ("results/review_normalization.json", None, None, REFIT),
}
for name in ("molmoact", "n17"):
    PAIRS[f"reliability_seeded_{name}.json"] = (f"seeded_samples/reliability_seeded_{name}/analysis.json", None, None, DIRECT)
for run in RUNS:
    PAIRS[f"vinfo_trigger_unc_probe_{run}_XL.json"] = (f"results/vinfo_trigger_unc_probe_{run}_XL.json", None, None, REFIT)
for run in RUNS:
    PAIRS[f"rigor_unc_probe_{run}_XL.json"] = ("results/rigor_summary.json", f"unc_probe_{run}_XL", "spread", REFIT)


def differences(reference, recomputed, path=""):
    """Yield (path, absolute difference) for every reference leaf; inf marks a mismatch."""
    if isinstance(reference, dict):
        for key, value in reference.items():
            if not isinstance(recomputed, dict) or key not in recomputed:
                yield f"{path}/{key}", float("inf")
            else:
                yield from differences(value, recomputed[key], f"{path}/{key}")
    elif isinstance(reference, list):
        if not isinstance(recomputed, list) or len(recomputed) != len(reference):
            yield path, float("inf")
        else:
            for i, (a, b) in enumerate(zip(reference, recomputed)):
                yield from differences(a, b, f"{path}[{i}]")
    elif isinstance(reference, (int, float)) and not isinstance(reference, bool):
        yield path, abs(reference - recomputed) if isinstance(recomputed, (int, float)) else float("inf")
    else:
        yield path, 0.0 if reference == recomputed else float("inf")


def main() -> int:
    outputs = result_directory()
    failed = missing = 0
    for name, (reference_file, reference_key, output_key, limit) in PAIRS.items():
        if not (outputs / name).exists():
            print(f"not run   {name}")
            missing += 1
            continue
        reference = json.loads((DATA / reference_file).read_text())
        recomputed = json.loads((outputs / name).read_text())
        if reference_key:
            reference, recomputed = reference[reference_key], recomputed[output_key]
        worst, worst_path, over = 0.0, "", 0
        for path, difference in differences(reference, recomputed):
            allowed = 0.05 if limit == REFIT and any(tag in path for tag in LOOSE) else limit
            over += difference > allowed
            if difference > worst:
                worst, worst_path = difference, path
        failed += over > 0
        status = "DIFFERS " if over else "ok      "
        print(f"{status}  {name}: largest difference {worst:.2g}" + (f" at {worst_path}" if worst else ""))
    print(f"{len(PAIRS) - missing} of {len(PAIRS)} outputs compared, {failed} outside the limits")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
