# Reproduction guide

Use the CPU environment in the [README](../README.md) and run the scripts from the repository root. The scripts write their results to `paper/build/recomputed/`, or to the directory named by `VLA_RESULTS_DIR`. `verify_records.py` and `analyze_silentfail.py` print to the terminal. Figures go to `paper/figures/`. The reference values are never overwritten. They are in `data/results/`, and the seeded analyses have theirs in `data/seeded_samples/*/analysis.json`. `record_checks.json` holds the expected values that `verify_records.py` tests.

| Paper result | Command | Time |
| --- | --- | --- |
| Tables 1 and 3, handoff probe refits | `python code/analysis/analyze_vinfo_trigger.py data/features/unc_probe_*_XL` | 3 min |
| Table 2 and Fig. S4, GR00T layer and block curves | `python code/analysis/summarize_layer_sweep.py` | seconds |
| Table 4 U1/U2 and Table S4, direct-spread checks | `python code/analysis/verify_records.py` | seconds |
| Table 4 U3, Fig. 3(b), and the matched probe settings of S2 | `python code/analysis/analyze_episode_cv_null.py` | 20 min |
| Table S1 and Fig. 3(a), one run per call | `python code/analysis/analyze_rigor.py data/features/unc_probe_n17_XL` | 4–46 min |
| Tables S2–S3, sampling repeatability | `python code/analysis/analyze_reliability_seeded.py data/seeded_samples/reliability_seeded_*` | seconds |
| Table S5 and the MolmoAct2 dip interval of IV-B | `python code/analysis/analyze_review_sensitivity.py` | seconds |
| S2, PCA width | `python code/analysis/probe_pca_sensitivity.py` | 4 min |
| S2 nested probe selection, S6 draw budget and coordinate scaling | `python code/analysis/analyze_review_normalization.py` | 8 min |
| IV-C, image-statistics baseline | `python code/analysis/exp_raw_pixel_baseline.py` | seconds |
| IV-D and S5, closed-loop statistics | `python code/analysis/analyze_silentfail.py` | seconds |
| Figs. 3, S1, and S2 | `python code/figures/plot_probing_figures.py` | seconds |

Times are for one BLAS thread (`OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`) on a 3.1 GHz Xeon. The Table S1 script is quickest for π₀.₅ and slowest for MolmoAct2. After running any of the scripts, compare their outputs with the references.

```bash
python code/analysis/check_reproduction.py
```

The check prints the largest difference from the reference for each recomputed file and lists the files that were not recomputed.

## Cross-validation folds

scikit-learn's `GroupKFold` spreads equal-sized groups over the folds in the order returned by an unstable sort. The order among ties differs between NumPy releases and CPU instruction sets. Here every source frame contributes the same number of records, so all frames tie and the fold of a frame depends on the machine.

The scripts therefore take their folds from `code/analysis/folds.py`. Running that file checks the stored assignments.

- Tables 1, 3, and S1 and the PCA-width check use the stored assignment in each run's `frame_folds.json`. It is the assignment `GroupKFold` gives under NumPy 1.26.4 on an x86 CPU with AVX-512, and it reproduces the reported tables. The file also stores the folds of the 100 bootstrap resamples behind the Table S1 intervals.
- The nested probe selection, the matched probe settings, the clean-reference distance, and the image baseline use `stable_folds`, which keeps tied frames in sorted order. It equals `GroupKFold` under NumPy 2.3.3 on x86 CPUs with AVX2, where these checks were run.

Calling `GroupKFold` directly in the pinned environment moves 20 to 24 frames per run to a different fold. The selected spread R² then changes by up to 0.03 (N1.5-DROID 0.20 to 0.23, π₀.₅ 0.42 to 0.41), the estimator true-positive rates by up to 0.10, and the high-drift estimator AUROC by up to 0.007. These are the second-machine differences that Section VIII and Supplementary Section S1 of the paper report with their source unresolved. The fold order accounts for them.

## Agreement with the reported values

Statistics computed directly from the stored records are identical to the references. This covers `verify_records.py`, `analyze_reliability_seeded.py`, `analyze_review_sensitivity.py`, `analyze_silentfail.py`, `summarize_layer_sweep.py`, and `exp_raw_pixel_baseline.py`.

Probe refits depend slightly on the linear-algebra build through the PCA and forest fits. In the pinned environment they differ from the references by the amounts below. The Table 1 and 3 outputs were identical under NumPy 1.26.4 and with NumPy's vectorized sorting disabled.

| Output | Largest difference from the reference |
| --- | --- |
| Tables 1 and 3, `vinfo_trigger_*.json` | 0.002 in R² and AUROC. Every table entry is unchanged at the printed precision. One true-positive rate differs: the MolmoAct2 high-drift estimator gives 0.275 against 0.26 |
| PCA width, `pca_sensitivity.json` | 0.0001 |
| Table S1, `rigor_*.json` | 0.004 in R² and 0.001 in the interval bounds of the spread rows. Their permutation percentiles are unchanged. The corruption-level permutation percentiles range from −0.086 to −0.003 against the reported −0.08 to 0.00 |
| Episode-held-out reference, `episode_cv_null.json` | 0.0001 |
| Nested selection and scaling, `review_normalization.json` | 0.001 |

Two printed values change. The estimator detection range in Section IV-C starts at 28% instead of 26%, from the MolmoAct2 rate above. The corruption-level permutation range in Table S1 starts at −0.09 instead of −0.08, because the N1.7 percentile is −0.086 where the original run gave −0.083. The Table S1 script takes that percentile from the top-scoring of the three probes, as the reported row did. That probe is the boosting probe for N1.5-gr1, N1.7, and MolmoAct2.

## Retained summaries and limits

S4 pools nonzero corruption levels and uses one drift median per run. S5 recomputes the labels at each nonzero level and averages the four AUROCs. All five main runs miss U1 by the point-estimate rule. The seeded check leaves the direction of the small MolmoAct2 dip unresolved.

The plotting script writes `f5.pdf` (Fig. 3), `f7.pdf` (Fig. S1), and `f10.pdf` (Fig. S2). It draws the reference values in `data/`, so the figures stay the same after a refit. Their content matches the figures in the paper. The bounding boxes of Figs. 3 and S1 differ by a few points because those two files were rendered with Matplotlib 3.11.1. `summarize_layer_sweep.py` writes `table2_layer_sweep.csv` and `fig_s4_layer_sweep.pdf` from the reported scores at 76 retained positions. Refitting those layer and block probes requires the original position-specific tensors. Token-pooling results and the earlier N1.5-DROID repeatability result are provided as retained summaries.

The main experiments used eight unseeded action draws per input. This artifact supports CPU reanalysis of those measurements and of the archived seeded samples. Replaying the simulator or reconstructing the image examples requires the original inputs. The closed-loop summaries cannot identify warning lead time.
