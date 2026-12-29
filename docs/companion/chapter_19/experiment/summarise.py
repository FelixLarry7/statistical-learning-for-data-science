"""Summaries of the Pilot B run. Usage: python summarise.py RESULTS_FOLDER OUT_FOLDER"""
import os, sys, glob, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import pilotB as pb
TARGET = {c: .5 if c <= 5 else 1.5 for c in pb.SET}

def rows(folder, c):
    e = np.load(os.path.join(folder, f"set{c:02d}.npz"))["est"]; t0 = TARGET[c]; n = pb.SET[c]["n"]; out = []
    for a, scheme in enumerate(("without", "with", "whole villages")):
        for b, l in enumerate(pb.LEARN):
            for k, clip in enumerate(pb.CLIPS):
                x = e[:, a, b, k]; t, s = x[:, 0], x[:, 1]
                if np.isnan(t).all(): continue
                assert np.isfinite(t).all() and np.isfinite(s).all(); B = len(t); hit = np.abs(t - t0) <= pb.Z * s; p, q = x[:, 2], x[:, 3]; r = dict(setting=c, model=pb.SET[c]["m"], n=n, kind=pb.SET[c]["kind"], cross_fitting=scheme, learner=l,
                    propensity_limit=clip if c > 5 else np.nan, replications=B, target=t0, bias=t.mean() - t0, bias_mcse=t.std(ddof=1) / B**.5, spread=t.std(ddof=1), mean_se=s.mean(), coverage=100 * hit.mean(), coverage_mcse=100 * np.sqrt(hit.mean() * (1 - hit.mean()) / B),
                    mean_length=2 * pb.Z * s.mean(), length_mcse=2 * pb.Z * s.std(ddof=1) / B**.5, error_treatment=x[:, 4].mean(), error_outcome=x[:, 5].mean())
                if np.isfinite(p).all(): h = np.abs(p - t0) <= pb.Z * q; r.update(plugin_bias=p.mean() - t0, plugin_bias_mcse=p.std(ddof=1) / B**.5, plugin_spread=p.std(ddof=1), plugin_coverage=100 * h.mean(), plugin_coverage_mcse=100 * np.sqrt(h.mean() * (1 - h.mean()) / B))
                if c == 12: z = np.abs(t - t0) <= pb.Z * x[:, 7]; r.update(coverage_village_se=100 * z.mean(), mean_village_se=x[:, 7].mean())
                if c in (10, 11): S = x[:, 6]; r.update(scale_S=np.nanmean(S) if np.isfinite(S).any() else np.nan, S_undefined=int(np.isnan(S).sum()))
                out.append(r)
    return out

if __name__ == "__main__":
    src, dst = sys.argv[1:3]; done = [int(os.path.basename(f)[3:5]) for f in sorted(glob.glob(os.path.join(src, "set*.npz")))]
    d = pd.DataFrame([r for c in done for r in rows(src, c)]); d.to_csv(os.path.join(dst, "pilotB_summary.csv"), index=False, float_format="%.6g"); print(len(d), "rows; settings", done, "; replications", sorted(d.replications.unique()))
