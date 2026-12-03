# Data provenance

The artifact provides numerical measurements for offline comparison. Each full-run record has a frame identifier, its corruption level, action spread, the pooled handoff vector, and the mean sampled action chunk. Episode indices are retained where present. The two seeded subsets provide 32 sampled action chunks per input. Closed-loop records contain episode outcomes, step and query counts, and spread summaries.

| Run | Numerical records | Upstream checkpoint and source |
| --- | --- | --- |
| GR00T N1.5, GR-1 | 200 frames, 1,000 records | [GR00T-N1.5-3B](https://huggingface.co/nvidia/GR00T-N1.5-3B), [GR-1 PickNPlace demos](https://github.com/NVIDIA/Isaac-GR00T/tree/n1.5-release/demo_data/robot_sim.PickNPlace) |
| GR00T N1.5, DROID | 100 frames, 500 records | Same checkpoint and episode 0 of the Isaac-GR00T DROID sample |
| GR00T N1.7, DROID | Same 100 frames, 500 records | [GR00T-N1.7-3B](https://huggingface.co/nvidia/GR00T-N1.7-3B) and episode 0 of the Isaac-GR00T DROID sample |
| MolmoAct2, LIBERO | 102 frames, 510 records | [MolmoAct2-LIBERO](https://huggingface.co/allenai/MolmoAct2-LIBERO) and Isaac-GR00T LIBERO demo episodes 0–2 |
| π₀.₅, DROID | 102 frames, 510 records | [OpenPI](https://github.com/Physical-Intelligence/openpi) `pi05_droid`, [LeRobot DROID 1.0.1](https://huggingface.co/datasets/lerobot/droid_1.0.1) episodes 0–2 |

Frame indices are evenly spaced within each sampled span and truncated to integers. GR-1 episodes 0–4 contribute 40, 45, 44, 39, and 32 frames. The three π₀.₅ clips correspond to [original DROID](https://droid-dataset.github.io/droid/the-droid-dataset.html) train shard/record pairs (75, 18), (198, 11), and (1656, 51), with zero-based indices. The two runs with three source clips use 34 frames per clip.

The image baseline uses one camera view for each of those frames. It reapplies the five corruption levels and records six grayscale statistics per variant in `data/pixel_statistics/`. Column order is mean, standard deviation, Laplacian variance, fraction of pixels below intensity 1, median absolute Laplacian, and the 5th–95th percentile range. Labels indicate corruption level at least 0.5, and groups identify the paired variants of each source frame.

## File formats

Each run directory in `data/features/` holds the following files.

| File | Contents |
| --- | --- |
| `records.jsonl` | One line per record: `id`, `frame_idx`, `corrupt` (level c), `action_std_mean` (sampling spread from eight draws), and `episode` where the run has several clips |
| `phi/<id>.npy` | Pooled handoff vector, float16. Length 2,048 for GR00T, 73,728 for MolmoAct2, and 9,216 for π₀.₅ |
| `phi/<id>_act.npy` | Mean of the eight sampled action chunks, float16, flattened to steps × coordinates |
| `frame_folds.json` | Fold of each source frame in the five-fold validation behind Tables 1, 3, and S1, and the folds of the 100 bootstrap resamples behind the Table S1 intervals ([details](REPRODUCING.md#cross-validation-folds)) |

In the three GR00T runs, `frame_idx` is the frame number in the source data. In the MolmoAct2 and π₀.₅ runs, it counts the selected frames from 0 to 101 across the three clips. The two `unc_probe_*_full` directories hold only the retained token-pooling scores. Each entry lists the Ridge and random forest R².

Each directory in `data/seeded_samples/` holds `records.jsonl`, `samples/<id>.npy` with the 32 draws as a float32 array of shape 32 × action dimension, `analysis.json` with the reference output of `analyze_reliability_seeded.py`, and `repro_check.json` with the records that were re-extracted to test bit-for-bit repeatability. Record ids match the main runs. Fields prefixed `july_` refer to the stored main-run record with the same id. For example, `july_action_std_mean` equals that record's `action_std_mean`, and `phi_cos_july` is the cosine similarity between the re-extracted and stored handoff vectors.

`data/closed_loop/e_silentfail_libero/records.json` lists one entry per episode: corruption level `c`, `task`, initial state `ep`, `success`, executed `steps`, policy queries `n_query`, and the mean and maximum spread over the episode's queries.

Result files keep the field names of the analysis code. `content` or `content_c` means corruption level. `self_unc`, `selfunc`, and `action_std` mean sampling spread. `trigger_degraded` and `trigger_higherror` hold the detection scores for c ≥ 0.5 and for high drift. The `vinfo_nats` entry holds R² scores despite its name.

The source datasets are [DROID by Khazatsky et al.](https://roboticsproceedings.org/rss20/p120.html) and [LIBERO by Liu et al.](https://github.com/Lifelong-Robot-Learning/LIBERO). Their dataset terms are documented upstream. Checkpoints are available from their publishers under the model-specific terms.

The records in `data/` are measurements made in this study. They are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and the analysis code is released under the [MIT License](../LICENSE).
