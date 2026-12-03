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

These commands reproduce Table 2 and the Fig. S4 curves, refit the image-statistics baseline, and render Figs. 3, S1, and S2. Each takes a few seconds. The [reproduction guide](docs/REPRODUCING.md) gives the command for every table, the probe refits that take minutes, and how closely each recomputed value matches the paper.

## Contents

| Path | Contents |
| --- | --- |
| `code/analysis/` | One script per table or check. `folds.py` fixes the cross-validation folds, and `check_reproduction.py` compares recomputed outputs with the references |
| `code/figures/` | Generators for Figs. 3, S1, and S2 |
| `data/features/` | Five runs with per-record handoff vectors, mean action chunks, and the fold assignment of the reported tables |
| `data/seeded_samples/` | 32 seeded action draws per input for 255 MolmoAct2 and 100 GR00T N1.7 records |
| `data/closed_loop/` | Summaries of 300 MolmoAct2 episodes |
| `data/pixel_statistics/` | Grayscale statistics for the image baseline |
| `data/results/` | Reference values behind the tables and figures |

Feature extraction and simulator rollouts need the model weights and a GPU. Those scripts are outside this CPU artifact. Section III and Supplementary Section S1 of the paper give the extraction settings.

## License

The code in `code/` is released under the [MIT License](LICENSE). The measurements in `data/` and the documentation are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The upstream checkpoints and datasets keep their own terms, which the [data provenance](docs/DATA_SOURCES.md) page links.

[Reproduction guide](docs/REPRODUCING.md) · [Data provenance](docs/DATA_SOURCES.md) · [Citation](CITATION.cff)
