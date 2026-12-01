"""Comparison figures from stored first-submission measurements (no inference)."""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from figure_style import FEATURES, RESULTS, FULL_W, BLUE, ORANGE, INK, MUTED, polish, save


def read_json(name):
    return json.loads((Path(RESULTS) / name).read_text())


RUNS = [
    ("N1.5\ngr1", "n15_gr1_XL", "N1.5_frozen_gr1"),
    ("N1.5\nDROID", "n15_droid_XL", "N1.5_frozen_droid"),
    ("N1.7\nDROID", "n17_XL", "N1.7_tunable_droid"),
    ("MolmoAct2\nLIBERO", "molmoact_XL", "MolmoAct2_LIBERO"),
    ("$\\pi_{0.5}$\nDROID", "pi0_XL", "pi0.5_DROID"),
]


def fig5():
    """Separate validation scopes; plot the signed episode scores literally."""
    rig = read_json("rigor_summary.json")["action_std"]
    epi = read_json("episode_cv_null.json")
    content = [read_json(f"vinfo_trigger_unc_probe_{key}.json")["vinfo_nats"]["content_R2"]
               for _, key, _ in RUNS]
    means = np.array([rig[key]["best_r2"] for _, _, key in RUNS])
    ci = np.array([rig[key]["ci95"] for _, _, key in RUNS])
    null = [rig[key]["perm_null_95"] for _, _, key in RUNS]
    reference_label = "permutation reference (95th pct.)"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL_W, 2.65),
                                gridspec_kw={"width_ratios": [2, 1]})
    fig.subplots_adjust(left=.08, right=.99, bottom=.30, top=.88, wspace=.36)
    x = np.arange(5)
    width = .34
    ax.bar(x - width / 2, content, width, color=BLUE,
           label="corruption level")
    ax.bar(x + width / 2, means, width, color=ORANGE,
           yerr=np.stack([means - ci[:, 0], ci[:, 1] - means]),
           error_kw={"elinewidth": .8, "capsize": 2, "ecolor": INK},
           label="spread (95% CI)")
    ax.hlines(null, x + .01, x + width, color=INK, ls=":", lw=1.2,
              label=reference_label)
    for i, (c, mean) in enumerate(zip(content, means)):
        ax.text(i - width / 2, c + .025, f"{c:.2f}", fontsize=7.5, ha="center")
        ax.text(i + width / 2, ci[i, 1] + .035, f"{mean:.2f}", fontsize=7.5, ha="center")
    ax.set_xticks(x, [r[0] for r in RUNS], fontsize=7.5)
    ax.set_ylabel("Handoff readout $R^2$")
    ax.set_ylim(-.09, 1.16)
    ax.set_yticks([0, .5, 1])
    ax.axhline(0, color=INK, lw=.6)
    ax.set_title("(a) Frame-grouped validation", fontsize=9, pad=8)
    polish(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(.50, -.28), ncol=2,
              fontsize=7.5, columnspacing=1.1, handlelength=1.5)

    # Each exploratory reference belongs to this validation scope; it is not a CI.
    rows = [("N1.5-gr1", "n15_gr1_XL"), ("MolmoAct2", "molmoact_XL"), ("$\\pi_{0.5}$", "pi0_XL")]
    for y, (label, key) in zip([2, 1, 0], rows):
        row = epi[f"unc_probe_{key}"]
        value, reference = row["episodeCV_selfunc"], row["null_p95"]
        bx.plot(value, y, "o", color=ORANGE, ms=5, zorder=3)
        bx.plot(reference, y, "|", color=INK, ms=11, mew=1.2, zorder=2)
        bx.text(value, y + .22, f"{value:+.4f}", fontsize=7.5, ha="center")
    bx.set_xlim(-.055, .065)
    bx.set_ylim(-.45, 2.55)
    bx.set_xticks([-.03, 0, .03, .06])
    bx.set_yticks([2, 1, 0], [label for label, _ in rows], fontsize=8)
    bx.tick_params(axis="y", length=0)
    bx.axvline(0, color="#aaaaaa", lw=.7)
    bx.set_xlabel("Spread readout $R^2$")
    bx.set_title("(b) Episode-held-out", fontsize=9, pad=8)
    polish(bx, "x")
    bx.spines["left"].set_visible(False)
    bx.legend(handles=[Line2D([], [], color=ORANGE, marker="o", ls="", ms=4,
                              label="spread score"),
                       Line2D([], [], color=INK, marker="|", ls="", ms=9,
                              label=reference_label)],
              loc="upper center", bbox_to_anchor=(.5, -.28), fontsize=7.2,
              handlelength=1, labelspacing=.5)
    save(fig, "f5")


def fig7():
    """Spread and normalized drift use separate axes; SD is descriptive dispersion."""
    fig, axes = plt.subplots(2, 5, figsize=(FULL_W, 2.65), sharex="col",
                             gridspec_kw={"height_ratios": [2, 1]})
    fig.subplots_adjust(left=.09, right=.99, top=.82, bottom=.18,
                        hspace=.28, wspace=.47)
    for i, (label, key, _) in enumerate(RUNS):
        directory = Path(FEATURES) / f"unc_probe_{key}"
        rows = [json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()]
        acts = {r["id"]: np.load(directory / "phi" / (r["id"] + "_act.npy")).astype(np.float32)
                for r in rows}
        frame = lambda r: r["id"].rsplit("_c", 1)[0]
        clean = {frame(r): acts[r["id"]] for r in rows if r["corrupt"] == 0}
        levels = np.array(sorted({r["corrupt"] for r in rows}))
        means, sds, drift = [], [], []
        for c in levels:
            group = [r for r in rows if r["corrupt"] == c]
            samples = [r["action_std_mean"] for r in group]
            means.append(np.mean(samples))
            sds.append(np.std(samples, ddof=1))
            drift.append(np.mean([np.linalg.norm(acts[r["id"]] - clean[frame(r)]) for r in group]))
        means, sds, drift = np.array(means), np.array(sds), np.array(drift)
        ax, bx = axes[:, i]
        ax.fill_between(levels, np.maximum(0, means - sds), means + sds,
                        color=BLUE, alpha=.18, lw=0)
        ax.plot(levels, means, "-s", color=BLUE, ms=2.8, lw=1.2)
        ax.set_ylim(0, (means + sds).max() * 1.12)
        ax.yaxis.set_major_locator(MaxNLocator(3))
        meets_u1 = np.all(np.diff(means) > 0) and means[-1] - means[0] > sds[0]
        verdict = "U1: pass" if meets_u1 else "U1: fail"
        ax.set_title(label + "\n" + verdict, fontsize=7.5, pad=6)
        bx.plot(levels, drift / drift.max(), "-o", color="#555555", ms=2.5, lw=1)
        bx.set_ylim(-.08, 1.12)
        bx.set_yticks([0, 1])
        bx.set_xticks([0, .5, 1], ["0", ".5", "1"])
        bx.set_xlabel("Corruption $c$", fontsize=7.5, labelpad=2)
        for axis in (ax, bx):
            axis.tick_params(labelsize=7)
            polish(axis)
    axes[0, 0].set_ylabel("Spread\n(native units)", fontsize=8)
    axes[1, 0].set_ylabel("Drift / max", fontsize=8)
    save(fig, "f7")
