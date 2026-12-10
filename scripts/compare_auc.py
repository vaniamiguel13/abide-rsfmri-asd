"""Paired comparison of AUCs from runs scored on the same sessions (e.g. the external ABIDE II test).
For each run vs the first (reference): AUC difference, DeLong p (sessions as units) and a 95% CI from a
subject bootstrap stratified by site (subjects resampled within their site, so every site keeps its size).
Extra entries "A+B[+C...]" average the probabilities of those runs (indices into the run list, 0-based).

--sites REGEX keeps only sessions whose site (scanner_manufacturer) fully matches it.

Usage: compare_auc.py <ref_run_glob> <run_glob> [...] [--fuse 0+1 0+1+2 ...] [--file predictions.csv] [--sites REGEX]"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]


def delong(y, a, b):
    """Two-sided DeLong test for two correlated AUCs (DeLong et al. 1988)."""
    def comps(s):
        pos, neg = s[y == 1], s[y == 0]
        cmp = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
        return cmp.mean(1), cmp.mean(0), cmp.mean()
    va, wa, aa = comps(a)
    vb, wb, ab = comps(b)
    sv, sw = np.cov(np.vstack([va, vb])), np.cov(np.vstack([wa, wb]))
    var = (sv[0, 0] + sv[1, 1] - 2 * sv[0, 1]) / len(va) + (sw[0, 0] + sw[1, 1] - 2 * sw[0, 1]) / len(wa)
    z = (aa - ab) / np.sqrt(var)
    return aa - ab, 2 * norm.sf(abs(z))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--fuse", nargs="*", default=[])
    ap.add_argument("--file", default="predictions.csv")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--sites", help="regex; keep only sessions whose site fully matches it")
    a = ap.parse_args()
    frames, names = [], []
    for pat in a.runs:
        hit = [h for h in sorted(glob.glob(str(ROOT / "data/derived/runs" / pat))) if (Path(h) / a.file).exists()]
        if not hit:
            sys.exit(f"no run with {a.file} matches {pat}")
        p = pd.read_csv(Path(hit[-1]) / a.file).set_index("session")
        frames.append(p)
        # run id without timestamp and the parts shared by all runs (atlas, model and tag remain)
        n = Path(hit[-1]).name[17:]
        for common in ("abide_ABIDE-I+ABIDE-II_", "ext-ABIDE-II_", "over18_", "asd_vs_tdc_", "_bp"):
            n = n.replace(common, "")
        if n in names:
            sys.exit(f"two runs give the same name {n}")
        names.append(n)
    if a.sites:
        keep = frames[0].index[frames[0]["scanner_manufacturer"].astype(str).str.fullmatch(a.sites)]
        if len(keep) == 0:
            sys.exit(f"no session's site matches {a.sites}")
        frames = [f.loc[f.index.intersection(keep)] for f in frames]
    base = frames[0]
    for f, n in zip(frames[1:], names[1:]):
        if set(f.index) != set(base.index) or not (f.loc[base.index, "y"] == base["y"]).all():
            sys.exit(f"{n}: different sessions or labels")
    y = base["y"].to_numpy()
    site = base["scanner_manufacturer"].to_numpy()
    subj = base["subject_id"].to_numpy()
    S = {n: f.loc[base.index, "p_ASD"].to_numpy() for n, f in zip(names, frames)}
    for spec in a.fuse:
        idx = [int(i) for i in spec.split("+")]
        S[" + ".join(names[i] for i in idx)] = np.mean([S[names[i]] for i in idx], axis=0)

    rng = np.random.default_rng(0)
    rows = {s: np.flatnonzero(subj == s) for s in np.unique(subj)}
    by_site = {st: np.unique(subj[site == st]) for st in np.unique(site)}
    boots = [np.concatenate([rows[s] for st, ss in by_site.items() for s in rng.choice(ss, len(ss))])
             for _ in range(a.boot)]
    ref = names[0]
    print(f"{len(y)} sessions, {len(rows)} subjects, {len(by_site)} sites; reference {ref}")
    for n, s in S.items():
        auc = roc_auc_score(y, s)
        b = np.array([roc_auc_score(y[i], s[i]) for i in boots])
        line = f"  {n:40s} AUC {auc:.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
        if n != ref:
            d, p = delong(y, s, S[ref])
            bd = b - np.array([roc_auc_score(y[i], S[ref][i]) for i in boots])
            line += (f"  diff {d:+.3f} [{np.percentile(bd, 2.5):+.3f}, {np.percentile(bd, 97.5):+.3f}]"
                     f"  DeLong p {p:.3f}")
        print(line)


if __name__ == "__main__":
    main()
