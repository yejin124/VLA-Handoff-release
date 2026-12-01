# Reproduction guide

Use the CPU environment in the [README](../README.md). Run the following scripts from the repository root. Reference outputs are in `data/results/` and generated output goes to `paper/build/recomputed/` or `paper/figures/`. Scripts using `VLA_RESULTS_DIR` can write their results to another directory.

| Paper result | Command |
| --- | --- |
| Tables 1 and 3, handoff probe refits | `python code/analysis/analyze_vinfo_trigger.py data/features/unc_probe_*_XL` |
| Table 2 and Fig. S4, GR00T layer and block curves | `python code/analysis/summarize_layer_sweep.py` |
| Table 4 U1/U2 and Table S4, direct-spread checks | `python code/analysis/verify_records.py` |
| Table 4 U3, episode-held-out reference | `python code/analysis/analyze_episode_cv_null.py` |
| Table S1, alternative probe | `python code/analysis/analyze_rigor.py data/features/unc_probe_n17_XL` (or another XL run) |
| Tables S2–S3, sampling repeatability | `python code/analysis/analyze_reliability_seeded.py data/seeded_samples/reliability_seeded_*` |
| Table S5, fixed-level detection | `python code/analysis/analyze_review_sensitivity.py` |
| S2, PCA width and nested probes | `python code/analysis/probe_pca_sensitivity.py`, `python code/analysis/analyze_review_normalization.py` |
| S6, draw budget and coordinate scaling | `python code/analysis/analyze_review_normalization.py` |
| IV-C, image-statistics baseline | `python code/analysis/exp_raw_pixel_baseline.py` |
| IV-D and S5, closed-loop statistics | `python code/analysis/analyze_silentfail.py` |

S4 pools nonzero corruption levels and uses one drift median per run. S5 recomputes the labels at each nonzero level and averages the four AUROCs. All five main runs miss U1 by the point-estimate rule. The seeded check leaves the direction of the small MolmoAct2 dip unresolved.

```bash
mkdir -p paper/build/recomputed
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/analysis/analyze_review_sensitivity.py > paper/build/recomputed/review_sensitivity.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python code/analysis/analyze_review_normalization.py > paper/build/recomputed/review_normalization.json
python code/figures/plot_probing_figures.py
```

The plotting script writes `f5.pdf` (Fig. 3), `f7.pdf` (Fig. S1), and `f10.pdf` (Fig. S2). `summarize_layer_sweep.py` writes `table2_layer_sweep.csv` and `fig_s4_layer_sweep.pdf` from the reported scores at 76 retained positions. Refitting those layer and block probes requires the original position-specific tensors. Token-pooling results and the earlier N1.5-DROID repeatability result are provided as retained summaries.

The main experiments used eight unseeded action draws per input. This artifact supports CPU reanalysis of those measurements and of the archived seeded samples. Numerical library changes can affect probe refits. The episodic permutation script performs 200 refits and may take time. Replaying the simulator or reconstructing the image examples requires the original inputs. The closed-loop summaries cannot identify warning lead time.
