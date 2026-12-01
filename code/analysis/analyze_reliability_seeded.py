"""Reliability and monotonicity statistics from the seeded J=32 re-runs (numpy/scipy only).

Reads <dir>/records.jsonl and <dir>/samples/<id>.npy (float32 [32, D]) and writes
reliability_seeded_<run>.json to the output directory. The reference copy is
<dir>/analysis.json. "July" and the july_ record fields refer to the stored main run
(J=8, unseeded), whose records are in data/features/. Protocol (fixed before the runs):

  action std = population std over the J samples, mean over action dims (Eq. 1; the main-run definition).
  1. Split-half reliability: Pearson r of action std between disjoint halves of the first J samples,
     J=8 (4 vs 4), J=16 (8 vs 8), J=32 (16 vs 16); Spearman-Brown projection 2r/(1+r) to the full J;
     overall and within each corruption level.
  2. Per-level mean action std at J=8 (first 8 samples) and J=32; adjacent-level differences;
     monotone or not; P(monotone) under the bootstrap; the c=0->1 rise against the per-frame SD
     at c=0 (the two U1 clauses). Same block for the stored July values.
  3. Consistency with July: correlation and mean ratio of the J=8 action std against the stored
     July action_std_mean of the same record ids.
  Extra (also fixed before the runs): the four disjoint J=8 blocks of the 32 samples as four
  replicates of the July design on identical inputs (level means, monotone flag).

Bootstrap: 10,000 resamples of frames (a frame's five levels stay together), fixed seed, percentile
95% CIs; where there is more than one episode, a second bootstrap resamples whole episodes.

Run: python code/analysis/analyze_reliability_seeded.py data/seeded_samples/reliability_seeded_*
     python code/analysis/analyze_reliability_seeded.py --selftest
"""
import sys, os, json, glob
from pathlib import Path
from output import result_directory
import numpy as np
from scipy import stats

B, SEED = 10000, 20261123


def stat(x):
    """x[..., J, D] -> action std."""
    return x.astype(np.float64).std(axis=-2).mean(axis=-1)


def pearson(a, b):
    """Pearson r along the last axis."""
    a = a - a.mean(-1, keepdims=True); b = b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5], axis=0).T.ravel()] if np.ndim(x) == 1 else \
        np.percentile(x, [2.5, 97.5], axis=0).T.tolist()


def split_half(a, b, idx):
    """a, b: [F, L] action std on the two halves. idx: [B, F] resampled frame indices."""
    def one(r, rb):
        return {"r": float(r), "r_ci": ci(rb), "sb": float(2 * r / (1 + r)), "sb_ci": ci(2 * rb / (1 + rb))}
    A, Bb = a[idx], b[idx]                                    # [B, F, L]
    out = {"overall": one(pearson(a.ravel(), b.ravel()), pearson(A.reshape(len(idx), -1), Bb.reshape(len(idx), -1)))}
    out["overall"]["spearman"] = float(stats.spearmanr(a.ravel(), b.ravel())[0])
    out["by_level"] = [one(pearson(a[:, l], b[:, l]), pearson(A[:, :, l], Bb[:, :, l])) for l in range(a.shape[1])]
    return out


def level_block(m, idx):
    """m: [F, L] action std. Level means, adjacent differences, monotonicity, the two U1 clauses."""
    M = m[idx].mean(1)                                        # [B, L]
    d, D = np.diff(m.mean(0)), np.diff(M, axis=1)
    out = {"means": m.mean(0).tolist(), "means_ci": ci(M), "adjacent_diffs": d.tolist(), "adjacent_diffs_ci": ci(D),
           "p_adjacent_diff_gt0": (D > 0).mean(0).tolist(),
           "monotone": bool((d > 0).all()), "p_monotone": float((D > 0).all(1).mean()),
           "rise_c0_to_c1": float(m[:, -1].mean() - m[:, 0].mean()), "rise_ci": ci(M[:, -1] - M[:, 0])}
    for ddof in (1, 0):
        sd, SD = m[:, 0].std(ddof=ddof), m[idx][:, :, 0].std(axis=1, ddof=ddof)
        rise, RISE = out["rise_c0_to_c1"], M[:, -1] - M[:, 0]
        out[f"sd_c0_ddof{ddof}"] = float(sd)
        out[f"rise_over_sd_c0_ddof{ddof}"] = float(rise / sd)
        out[f"rise_over_sd_c0_ddof{ddof}_ci"] = ci(RISE / SD)
        out[f"rise_exceeds_sd_c0_ddof{ddof}"] = bool(rise > sd)
        out[f"p_rise_exceeds_sd_c0_ddof{ddof}"] = float((RISE > SD).mean())
    out["u1_pass_ddof1"] = bool(out["monotone"] and out["rise_exceeds_sd_c0_ddof1"])
    return out


def analyze(X, july, episode, extra=None):
    """X: [F, L, 32, D] samples; july: [F, L] stored July action std; episode: [F] episode id per frame."""
    F = X.shape[0]
    rng = np.random.RandomState(SEED)
    boots = {"frame_bootstrap": rng.randint(0, F, size=(B, F))}
    eps = np.unique(episode)
    if len(eps) > 1:   # whole-episode resampling (episodes have equal frame counts here)
        members = np.stack([np.where(episode == e)[0] for e in eps])
        boots["episode_bootstrap"] = members[rng.randint(0, len(eps), size=(B, len(eps)))].reshape(B, -1)
    halves = {f"J{J}_{J // 2}v{J // 2}": (stat(X[:, :, :J // 2]), stat(X[:, :, J // 2:J])) for J in (8, 16, 32)}
    m = {"J8": stat(X[:, :, :8]), "J32": stat(X), "july_J8_unseeded": july}
    res = dict(extra or {})
    res["bootstrap"] = {"resamples": B, "seed": SEED, "ci": "percentile 95%"}
    res["split_half"] = {bn: {k: split_half(a, b, idx) for k, (a, b) in halves.items()} for bn, idx in boots.items()}
    res["levels"] = {k: {bn: level_block(v, idx) for bn, idx in boots.items()} for k, v in m.items()}
    if len(eps) > 1:
        res["split_half"]["per_episode"] = {k: [float(pearson(a[episode == e].ravel(), b[episode == e].ravel())) for e in eps]
                                            for k, (a, b) in halves.items()}
        res["levels_per_episode"] = {k: [{"episode": int(e), "means": v[episode == e].mean(0).tolist(),
                                          "monotone": bool((np.diff(v[episode == e].mean(0)) > 0).all())} for e in eps]
                                     for k, v in m.items()}
    res["j8_replicates"] = [{"samples": f"{8 * i}-{8 * i + 7}", "means": stat(X[:, :, 8 * i:8 * i + 8]).mean(0).tolist(),
                             "monotone": bool((np.diff(stat(X[:, :, 8 * i:8 * i + 8]).mean(0)) > 0).all())} for i in range(4)]
    a = m["J8"]
    res["july_consistency"] = {
        "pearson_r": float(pearson(a.ravel(), july.ravel())), "spearman": float(stats.spearmanr(a.ravel(), july.ravel())[0]),
        "pearson_r_by_level": pearson(a.T, july.T).tolist(),
        "ratio_of_means_new_over_july": float(a.mean() / july.mean()),
        "ratio_of_means_by_level": (a.mean(0) / july.mean(0)).tolist(),
        "median_record_ratio": float(np.median(a / july)),
        "july_level_means": july.mean(0).tolist(), "new_J8_level_means": a.mean(0).tolist()}
    return res


def load(d):
    R = sorted((json.loads(l) for f in glob.glob(os.path.join(d, "records*.jsonl")) for l in open(f)),
               key=lambda r: r["record_index"])
    assert len({r["id"] for r in R}) == len(R), "duplicate record ids"
    frames, levels = sorted({r["frame"] for r in R}), sorted({r["corrupt"] for r in R})
    assert len(R) == len(frames) * len(levels), f"incomplete grid: {len(R)} records"
    S = np.stack([np.load(os.path.join(d, "samples", r["id"] + ".npy")) for r in R])
    assert S.dtype == np.float32 and S.shape[1] == 32, (S.dtype, S.shape)
    order = np.array(sorted(range(len(R)), key=lambda i: (R[i]["frame"], R[i]["corrupt"]))).reshape(len(frames), len(levels))
    X = S[order]
    july = np.array([R[i]["july_action_std_mean"] for i in order.ravel()]).reshape(order.shape)
    episode = np.array([R[i].get("episode", 0) for i in order[:, 0]])
    cos = np.array([r["phi_cos_july"] for r in R]); mx = np.array([r["phi_maxabs_july"] for r in R])
    rel = np.array([r["phi_relL2_july"] for r in R]); cl = np.array([r["corrupt"] for r in R])
    s16 = stat(S.astype(np.float16)); s32 = stat(S)
    extra = {"meta": {"dir": os.path.basename(os.path.normpath(d)), "n_records": len(R), "n_frames": len(frames),
                      "levels": levels, "J": 32, "action_dim": int(S.shape[2]),
                      "episodes": sorted({int(e) for e in episode}),
                      "action_std_definition": "population std (ddof=0) over the J samples, mean over action dims"},
             "input_match_vs_july_phi": {
                 "n_checked": len(R), "cos_min": float(cos.min()), "cos_median": float(np.median(cos)),
                 "maxabs_max": float(mx.max()), "maxabs_median": float(np.median(mx)),
                 "relL2_max": float(rel.max()), "relL2_median": float(np.median(rel)),
                 "by_level": [{"corrupt": c, "cos_min": float(cos[cl == c].min()), "maxabs_max": float(mx[cl == c].max()),
                               "relL2_max": float(rel[cl == c].max())} for c in levels],
                 "phi_identical_across_J_calls": bool(all(r["phi_same_across_J"] for r in R))},
             "float16_storage_effect": {"note": "relative change of per-record action std (J=32) if samples had been stored as float16",
                                        "max_rel": float(np.abs(s16 / s32 - 1).max()), "median_rel": float(np.median(np.abs(s16 / s32 - 1)))}}
    rp = os.path.join(d, "repro_check.json")
    if os.path.exists(rp):
        extra["bit_reproducibility"] = json.load(open(rp))
    return X, july, episode, extra


def show(res):
    L = res["meta"]["levels"]
    f = lambda v, p=5: " ".join(f"{x:.{p}f}" for x in v)
    print(f"\n=== {res['meta']['dir']}: n={res['meta']['n_records']} ({res['meta']['n_frames']} frames x {len(L)} levels), D={res['meta']['action_dim']}")
    print("input match:", json.dumps({k: v for k, v in res["input_match_vs_july_phi"].items() if k != "by_level"}))
    for bn, blk in res["split_half"].items():
        if bn == "per_episode":
            print("split-half r per episode:", {k: [round(x, 3) for x in v] for k, v in blk.items()}); continue
        print(f"-- split-half ({bn}): r [95% CI] | Spearman-Brown [95% CI]")
        for k, v in blk.items():
            rows = [("overall", v["overall"])] + [(f"c={c}", x) for c, x in zip(L, v["by_level"])]
            for name, x in rows:
                print(f"  {k:10s} {name:8s} r={x['r']:.3f} [{x['r_ci'][0]:.3f},{x['r_ci'][1]:.3f}]  SB={x['sb']:.3f} [{x['sb_ci'][0]:.3f},{x['sb_ci'][1]:.3f}]")
    for k, blks in res["levels"].items():
        for bn, v in blks.items():
            print(f"-- levels {k} ({bn}): means {f(v['means'])}")
            print("     CI  " + " ".join(f"[{a:.5f},{b:.5f}]" for a, b in v["means_ci"]))
            print("     adjacent diffs " + " ".join(f"{d:+.5f} [{a:+.5f},{b:+.5f}]" for d, (a, b) in zip(v["adjacent_diffs"], v["adjacent_diffs_ci"])))
            print(f"     P(diff>0) {f(v['p_adjacent_diff_gt0'], 3)}  monotone={v['monotone']}  P(monotone)={v['p_monotone']:.3f}")
            print(f"     rise={v['rise_c0_to_c1']:.5f} [{v['rise_ci'][0]:.5f},{v['rise_ci'][1]:.5f}]  SD(c=0)={v['sd_c0_ddof1']:.5f}  "
                  f"rise/SD={v['rise_over_sd_c0_ddof1']:.3f} [{v['rise_over_sd_c0_ddof1_ci'][0]:.3f},{v['rise_over_sd_c0_ddof1_ci'][1]:.3f}]  "
                  f"P(rise>SD)={v['p_rise_exceeds_sd_c0_ddof1']:.3f}  U1={v['u1_pass_ddof1']}")
    for k, v in res.get("levels_per_episode", {}).items():
        for e in v:
            print(f"-- levels {k} episode {e['episode']}: {f(e['means'])} monotone={e['monotone']}")
    for r in res["j8_replicates"]:
        print(f"-- J=8 replicate (samples {r['samples']}): {f(r['means'])} monotone={r['monotone']}")
    c = res["july_consistency"]
    print(f"-- vs July: r={c['pearson_r']:.3f} spearman={c['spearman']:.3f} by level {f(c['pearson_r_by_level'], 3)}; "
          f"ratio of means {c['ratio_of_means_new_over_july']:.3f} by level {f(c['ratio_of_means_by_level'], 3)}; median record ratio {c['median_record_ratio']:.3f}")
    print("float16:", res["float16_storage_effect"], " repro:", res.get("bit_reproducibility"))


def selftest():
    """Synthetic check: i.i.d. Gaussian samples with a per-record sigma that rises with level."""
    rng = np.random.RandomState(0)
    F, L, D = 60, 5, 20
    sigma = np.exp(rng.normal(0, 0.5, (F, 1))) * (1 + np.arange(L))[None] * 0.01
    X = rng.normal(0, 1, (F, L, 32, D)) * sigma[:, :, None, None]
    res = analyze(X, stat(X[:, :, :8]), np.repeat([0, 1, 2], F // 3))
    fb = res["split_half"]["frame_bootstrap"]
    assert abs(fb["J8_4v4"]["overall"]["sb"] - fb["J16_8v8"]["overall"]["r"]) < 0.02      # SB(4v4) ~ r(8v8)
    lv = res["levels"]["J32"]["frame_bootstrap"]
    assert lv["monotone"] and lv["p_monotone"] > 0.99 and np.allclose(lv["means"], stat(X).mean(0))
    assert abs(res["july_consistency"]["pearson_r"] - 1) < 1e-12 and "episode_bootstrap" in res["levels"]["J8"]
    flat = analyze(rng.normal(0, 0.01, (F, L, 32, D)), stat(X[:, :, :8]), np.zeros(F, int))
    assert flat["levels"]["J32"]["frame_bootstrap"]["p_monotone"] < 0.2                    # ~1/120 for a flat signal
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest(); sys.exit(0)
    if not sys.argv[1:]:
        sys.exit("usage: python code/analysis/analyze_reliability_seeded.py data/seeded_samples/reliability_seeded_*")
    for d in sys.argv[1:]:
        X, july, episode, extra = load(d)
        res = analyze(X, july, episode, extra)
        output = result_directory() / f"{Path(d).name}.json"
        output.write_text(json.dumps(res, indent=1) + "\n")
        show(res)
        print("->", output)
