"""Threshold correction with a few local subjects, validated in leave-site-out (LSO) on ALL sites; no retraining.

Fused 4-way+MIL LSO predictions, first session per subject, z = logit(p), decision z' >= 0. Per site and draw, up to
15 TDC and 10 ASD (never more than half of a class) are set aside; every rule is tested on the same other subjects.
  TDC-only   z' = z - k/(k+lam) (mean z of k local TDC - mean over the OTHER sites of their TDC mean z);
             lam in {5, 10, 20} chosen on the other sites
  labelled   z' = z + b, class-balanced logistic loss on k/2 ASD + k/2 TDC, prior b ~ N(0, tau^2); tau^2 = 1 or the
             variance of the unpenalised b over the other sites with >= 5 per class ('hier')
Primary score, fixed in advance: mean over sites of min(sens, spec); then its worst quarter of sites. Sites weigh the
same; the CI is a bootstrap over sites of the change against p >= 0.5. Usage: python scripts/local_threshold_lso.py"""
import numpy as np

from threshold_diag import M, logit, table

DRAWS, LAMS = 100, (5, 10, 20)


def shift(z, y, tau2):
    n1, n0 = max(y.sum(), 1), max((1 - y).sum(), 1)
    w, b = np.where(y == 1, 0.5 / n1, 0.5 / n0) * len(y), 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(z + b)))
        b += np.clip(((w * (y - q)).sum() - b / tau2) / ((w * q * (1 - q)).sum() + 1 / tau2), -2, 2)
    return b


if __name__ == "__main__":
    s = table(M, "", "lso_predictions.csv").groupby("subject_id", as_index=False).first()
    s["z"] = logit(s[list(M)].mean(axis=1))
    sites = [(g.z[g.y == 1].to_numpy(), g.z[g.y == 0].to_numpy()) for _, g in s.groupby("site") if g.y.nunique() == 2]
    S = len(sites)
    small = [min(len(a), len(b)) < 10 for a, b in sites]
    print(f"{S} sites, {sum(len(a) + len(b) for a, b in sites)} subjects; {sum(small)} sites with < 10 in a class")
    tdc = np.array([b.mean() for _, b in sites])
    bfull = np.array([shift(np.r_[a, b], np.r_[np.ones(len(a)), np.zeros(len(b))], 1e6) if min(len(a), len(b)) >= 5 else np.nan for a, b in sites])
    print(f"SD over sites of the full-site shift b: {np.nanstd(bfull, ddof=1):.2f}")
    rules = ["p >= 0.5"] + [f"TDC k={k} lam={v}" for k in (5, 10, 15) for v in LAMS] + [f"labelled k={k} {h}" for k in (5, 10, 20) for h in ("tau=1", "hier")]
    R = np.zeros((S, len(rules), DRAWS, 2))
    rng = np.random.default_rng(0)
    for i, (a, b) in enumerate(sites):
        o = np.arange(S) != i
        ref, tau2 = tdc[o].mean(), np.nanvar(bfull[o], ddof=1)
        na, nb = min(10, len(a) // 2), min(15, len(b) // 2)
        for d in range(DRAWS):
            pa, pb = rng.permutation(a), rng.permutation(b)
            ta, tb = pa[na:], pb[nb:]
            c = [0.0]
            for k in (5, 10, 15):
                x = pb[:min(k, nb)]
                c += [-len(x) / (len(x) + v) * (x.mean() - ref) if len(x) else 0.0 for v in LAMS]
            for k in (5, 10, 20):
                xa, xb = pa[:min(k // 2, na)], pb[:min(k - k // 2, nb)]
                x, y = np.r_[xa, xb], np.r_[np.ones(len(xa)), np.zeros(len(xb))]
                c += [shift(x, y, t) if len(x) else 0.0 for t in (1.0, tau2)]
            R[i, :, d] = [((ta + v >= 0).mean(), (tb + v < 0).mean()) for v in c]
    score = R.min(axis=3).mean(axis=2)  # site x rule
    final, picked = {rules[0]: R[:, 0]}, {}
    for k, j in ((5, 1), (10, 4), (15, 7)):  # nested choice of lam on the other sites
        ch = [j + int(np.argmax(np.delete(score, i, 0)[:, j:j + 3].mean(0))) for i in range(S)]
        final[f"TDC k={k}"] = np.stack([R[i, c] for i, c in enumerate(ch)])
        picked[k] = {LAMS[c - j]: ch.count(c) for c in set(ch)}
    for j in range(10, len(rules)):
        final[rules[j]] = R[:, j]
    print("lam chosen (times over sites):", picked)
    bs = np.random.default_rng(1).integers(0, S, (5000, S))
    base = None
    for n, r in final.items():
        line = f"  {n:20s} sens {r[..., 0].mean():.3f} spec {r[..., 1].mean():.3f}  min(sens,spec) {r.min(2).mean():.3f}  "
        sc = r.min(2).mean(1)
        q = np.sort(sc)[:S // 4].mean()
        line += f"worst quarter {q:.3f}  bal.acc {r.mean():.3f}  |sens-spec| {abs(r[..., 0] - r[..., 1]).mean():.3f}"
        if base is None:
            base = r
        else:
            d = np.c_[sc - base.min(2).mean(1), (r - base).mean((1, 2))]
            lo, hi = np.percentile(d[bs].mean(1), [2.5, 97.5], axis=0)
            line += f" | change min {d[:, 0].mean():+.3f} [{lo[0]:+.3f},{hi[0]:+.3f}]  bal.acc {d[:, 1].mean():+.3f} [{lo[1]:+.3f},{hi[1]:+.3f}]"
        print(line)
