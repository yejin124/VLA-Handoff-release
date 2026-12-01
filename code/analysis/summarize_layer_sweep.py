"""Regenerate Table 2 statistics and Fig. S4 from the archived probe scores."""

import argparse
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import matplotlib.pyplot as plt

from output import result_directory

ROOT = Path(__file__).resolve().parents[2]
SCORES = ROOT / "data/results/layer_sweeps"
RUNS = (("n15", "N1.5 (gr1)"), ("n17", "N1.7 (DROID)"))
STAGES = (("S2", "Language layers", "Layer"), ("S1", "Action blocks", "Block"))
SERIES = (
    ("content", 0, "Corruption, ridge", "royalblue", "--", ""),
    ("content", 1, "Corruption, forest", "navy", "-", "o"),
    ("action_std", 0, "Spread, ridge", "darkorange", "--", ""),
    ("action_std", 1, "Spread, forest", "firebrick", "-", "o"),
)


def rounded(value):
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="default: the shared output directory")
    output = parser.parse_args().output_dir or result_directory()
    output.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 5.0), sharey=True)
    with (output / "table2_layer_sweep.csv").open("w", newline="") as stream:
        table = csv.writer(stream)
        table.writerow(["Run", "Stage", "Count", "Ridge mean", "Ridge max", "Forest mean", "Forest max"])
        for (run, label), row in zip(RUNS, axes):
            records = json.loads((SCORES / f"{run}.json").read_text(), parse_float=Decimal)
            for (prefix, stage, position), axis in zip(STAGES, row):
                values = [records[key] for key in sorted(records) if key.startswith(prefix)]
                summary = []
                for probe in range(2):
                    spread = [record["action_std"][probe] for record in values]
                    summary.extend((rounded(sum(spread) / len(spread)), rounded(max(spread))))
                table.writerow([label, stage, len(values), *summary])
                for field, probe, name, color, line, marker in SERIES:
                    axis.plot(range(1, len(values) + 1), [float(r[field][probe]) for r in values],
                              label=name, color=color, linestyle=line, marker=marker, markersize=2)
                axis.set(title=f"{label}, {stage.lower()}", xlabel=f"{position} position", ylabel="$R^2$",
                         ylim=(-0.65, 1.08))
                axis.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=8)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(output / "fig_s4_layer_sweep.pdf", bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
