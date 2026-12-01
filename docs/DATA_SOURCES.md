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

The source datasets are [DROID by Khazatsky et al.](https://roboticsproceedings.org/rss20/p120.html) and [LIBERO by Liu et al.](https://github.com/Lifelong-Robot-Learning/LIBERO). Their dataset terms are documented upstream. Checkpoints are available from their publishers under the model-specific terms. Project-wide reuse terms remain unspecified.
