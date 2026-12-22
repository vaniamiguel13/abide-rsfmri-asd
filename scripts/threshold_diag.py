"""Where does the site drift of the decision threshold come from? Stored predictions, first session per subject.

Per member and fusion: z = logit(p); a site's offset = mean of its ASD mean and TDC mean of z (prevalence-free).
drift = SD of the true site offsets (variance of the offsets minus their sampling variance) divided by the pooled
within-site, within-class SD of z, so members with steeper logits are comparable. Sites with >= 5 per class.
Usage: python scripts/threshold_diag.py"""
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

O = "_over18_asd_vs_tdc_"
M = {"S200": f"schaefer200tian32{O}tangent-confounds_logreg_bp_u18", "S400": f"schaefer400tian32{O}tangent-confounds_logreg_bp_u18atl",
     "DiFuMo": f"difumo256{O}tangent-confounds_logreg_bp_u18atl", "rtangent": f"schaefer200tian32{O}rtangent-confounds_logreg_bp_u18rt",
     "MIL": f"schaefer200tian32{O}wbag_milattn_bp_u18milattn"}
F = {"S200": f"schaefer200tian32{O}fdres:tangent-confoundsnofd_logreg_bp_u18nofd", "S400": f"schaefer400tian32{O}fdres:tangent-confoundsnofd_logreg_bp_u18nofd",
     "DiFuMo": f"difumo256{O}fdres:tangent-confoundsnofd_logreg_bp_u18nofd", "rtangent": f"schaefer200tian32{O}fdres:rtangent-confoundsnofd_logreg_bp_u18nofd"}
PROTO = (("CV", "", "predictions.csv"), ("LSO", "", "lso_predictions.csv"), ("I->II", "ext-ABIDE-II_", "predictions.csv"), ("II->I", "ext-ABIDE-I_", "predictions.csv"))


def load(core, prefix, fname):
    d = [x for x in sorted(glob.glob(f"data/derived/runs/*_abide_ABIDE-I+ABIDE-II_{prefix}{core}")) if os.path.exists(f"{x}/{fname}")][-1]
    return pd.read_csv(f"{d}/{fname}").set_index("session").sort_index()


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def table(models, prefix, fname):
    d = {k: load(c, prefix, fname) for k, c in models.items()}
    s = next(iter(d.values()))[["subject_id", "scanner_manufacturer", "y"]].rename(columns={"scanner_manufacturer": "site"})
    for k, v in d.items():
        s[k] = v.loc[s.index, "p_ASD"]
    return s


def describe(s, col):
    z, rows, v, df = pd.Series(logit(s[col]), s.index), [], 0, 0
    for site, g in s.groupby("site"):
        a, b = z[g.index[g.y == 1]], z[g.index[g.y == 0]]
        if min(len(a), len(b)) < 5:
            continue
        rows.append((site, (a.mean() + b.mean()) / 2, (a.var() / len(a) + b.var() / len(b)) / 4))
        v, df = v + a.var() * (len(a) - 1) + b.var() * (len(b) - 1), df + len(a) + len(b) - 2
    r, sd = pd.DataFrame(rows, columns=["site", "o", "se2"]).set_index("site"), np.sqrt(v / df)
    return r.o / sd, np.sqrt(max(r.o.var() - r.se2.mean(), 0)) / sd


if __name__ == "__main__":
    print("# Ridge members only (no MIL), all sessions: AUC with FD vs FD regressed out of the connectivity (fdres)")
    for n, pre, f in PROTO:
        a, b = table(M, pre, f), table(F, pre, f)
        r = list(F)
        q = {"5 members": a[list(M)].mean(axis=1), "4 ridge": a[r].mean(axis=1), "4 ridge fdres": b[r].mean(axis=1),
             "4 fdres + MIL": (b[r].sum(axis=1) + a.MIL) / 5}
        print(f"  {n:6s}" + "  ".join(f"{k} {roc_auc_score(a.y, v):.3f}" for k, v in q.items()))
    for n, pre, f in PROTO[1:]:
        s = table(M, pre, f).groupby("subject_id", as_index=False).first()
        s["fusion"] = s[list(M)].mean(axis=1)
        print(f"\n# {n}: {len(s)} subjects")
        off = {}
        for k in [*M, "fusion"]:
            off[k], dr = describe(s, k)
            pos, y, p = s[k] >= 0.5, s.y == 1, s[k]
            print(f"  {k:9s} drift {dr:.2f}  mean offset {off[k].mean():+.2f}  sens {pos[y].mean():.3f} spec {(~pos[~y]).mean():.3f}  "
                  f"Brier {((p - s.y) ** 2).mean():.3f}  mean p - prevalence {p.mean() - s.y.mean():+.3f}")
        w = pd.DataFrame(off)
        c = w[list(M)].corr().to_numpy()
        print(f"  correlation of the site offsets between members: {c[np.triu_indices(5, 1)].min():.2f} to {c[np.triu_indices(5, 1)].max():.2f}")
        w = w.sort_values("fusion")
        print("  lowest / highest sites (offset in within-class SD):")
        print("   " + w.iloc[[0, 1, 2, -3, -2, -1]].round(2).to_string().replace("\n", "\n   "))
        if n == "LSO":
            print("  mean offset ABIDE I vs II:", w.groupby(w.index.str.startswith("II-")).fusion.mean().round(2).to_dict())
