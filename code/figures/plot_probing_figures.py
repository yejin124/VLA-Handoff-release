"""Recreate the numerical figures in the article and supplement."""
import json

import numpy as np

from figure_style import BLUE, CLOSED_LOOP, COL_W, INK, ORANGE, polish, plt, save
from plot_handoff_comparisons import fig5, fig7


def fig10():
    """Completed-episode outcomes; no inference about warning onset."""
    records = CLOSED_LOOP / "e_silentfail_libero/records.json"
    r = json.loads(records.read_text())
    by = lambda **kw: [x for x in r if all(x[k] == v for k, v in kw.items())]
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.85))
    # (a) SR vs c
    ax = axes[0]
    cs = [0.0, 0.5, 1.0]
    srs, los, his = [], [], []
    for c in cs:
        episodes = by(c=c)
        rates = np.array([np.mean([x["success"] for x in episodes if x["task"] == task])
                          for task in sorted({x["task"] for x in episodes})])
        srs.append(rates.mean())
        half = 1.96 * rates.std(ddof=1) / np.sqrt(len(rates))
        los.append(max(0, rates.mean() - half)); his.append(min(1, rates.mean() + half))
    srs, los, his = np.array(srs), np.array(los), np.array(his)
    ax.bar([0, 1, 2], srs, 0.62, color=BLUE)
    # A constant observed rate at c=1 does not justify a zero-width population CI.
    ax.errorbar([0, 1], srs[:2], yerr=[srs[:2]-los[:2], his[:2]-srs[:2]],
                fmt="none", elinewidth=.8, capsize=2, color=INK)
    for c, rate, low, high in zip(cs[:2], srs[:2], los[:2], his[:2]):
        print(f"c={c}: task success {rate:.2f}, interval [{low:.2f}, {high:.2f}]")
    for i, v in enumerate(srs):
        if v > 0.15:
            ax.text(i, v - 0.03, f"{v:.2f}", ha="center", va="top", fontsize=7.5,
                    fontweight="bold", color="white")
        else:
            ax.text(i, v + 0.06, f"{v:.2f}", ha="center", fontsize=7.5,
                    fontweight="bold", color=INK)
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_xlabel("corruption $c$"); ax.set_ylabel("task success rate")
    ax.set_ylim(0, 1.15)
    ax.text(0.03, 0.97, "(a)", transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", va="top")
    polish(ax)
    # (b) descriptive means conditioned on completed-episode outcome
    ax = axes[1]
    g_clean = np.mean([x["spread_mean"] for x in by(c=0.0)])
    g_ontask = np.mean([x["spread_mean"] for x in by(c=0.5) if x["success"]])
    g_div05 = np.mean([x["spread_mean"] for x in by(c=0.5) if not x["success"]])
    g_div10 = np.mean([x["spread_mean"] for x in by(c=1.0) if not x["success"]])
    vals = [g_clean, g_ontask, g_div05, g_div10]
    cols = [BLUE, BLUE, ORANGE, ORANGE]
    ax.bar([0, 1, 2, 3], vals, 0.62, color=cols)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["$c{=}0$\nall", "$c{=}0.5$\nsucc.", "$c{=}0.5$\nfail.", "$c{=}1$\nfail."],
                       fontsize=6.6)
    ax.set_ylim(0, 0.0325)
    ax.set_ylabel("episode-mean spread")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.0009, f"{v:.4f}"[1:], ha="center", fontsize=6.8, color=INK)
    ax.text(0.03, 0.97, "(b)", transform=ax.transAxes, fontsize=8.5,
            fontweight="bold", va="top")
    # The blue/red split plus the on-task/lost tick labels carry the reading;
    # the interpretation is stated in the caption rather than on the axes.
    polish(ax)
    fig.suptitle("Closed loop on LIBERO-spatial (MolmoAct2)",
                 fontsize=8.5, fontweight="bold", color=INK, y=1.08)
    fig.subplots_adjust(wspace=0.50)
    save(fig, "f10")


if __name__ == "__main__":
    fig5()
    fig7()
    fig10()
