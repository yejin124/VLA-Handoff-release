# Decodable Degradation, Undependable Action Spread

CPU reproduction artifact for *Decodable Degradation, Undependable Action Spread: Probing the System-2-to-System-1 Handoff in Dual-System VLA Models*, by Yejin Jo and Minsu Jang.

The artifact includes the numerical inputs used to analyze five checkpoint–dataset runs, two seeded sampling subsets, and 300 completed MolmoAct2 episodes. It reproduces the reported comparisons from stored measurements. The input videos, model weights, and simulator traces are held separately.

## Quick start

From a clone of this repository, use Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r config/requirements-cpu.txt
python code/analysis/verify_records.py
```

The check recomputes five pooled high-drift AUROCs and their frame-bootstrap intervals, the seeded split-half correlations, and the closed-loop outcome statistics. The expected MolmoAct2 completed-episode AUROC at corruption 0.5 is 0.874.

```bash
python code/analysis/summarize_layer_sweep.py
python code/analysis/exp_raw_pixel_baseline.py
python code/figures/plot_probing_figures.py
```

These commands reproduce Table 2 and the Fig. S4 curves, refit the image-statistics baseline, and render Figs. 3, S1, and S2.

[Reproduction guide](docs/REPRODUCING.md) · [Data provenance](docs/DATA_SOURCES.md) · [Citation](CITATION.cff)
