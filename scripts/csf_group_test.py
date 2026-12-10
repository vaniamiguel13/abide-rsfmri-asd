"""ASD vs TDC difference in global BOLD - CSF inflow coupling on the scans where it is measurable
(ABIDE I + II). One scan per participant (first run). OLS: measure ~ ASD + age + sex + mean FD +
site; p from 5000 permutations of the diagnosis within site. Aggregates only."""
import glob, os
import numpy as np, pandas as pd

D = []
for ds, tsdir in (("I", "abide_ts_v2"), ("II", "abide2_ts_bj")):
    c = pd.read_csv(f"/data/datasets/vmiguel/csf_inflow/abide{'1' if ds == 'I' else '2'}.csv")
    c = c[c.csf_ok == 1].copy()
    fd = []
    for s in c.session:
        f = f"/data/datasets/vmiguel/{tsdir}/per_scan/{s}.npz"
        fd.append(float(np.load(f)["mean_fd_jenkinson"]) if os.path.exists(f) else np.nan)
    c["fd"] = fd; c["ds"] = ds; c["pid"] = c.session.str.split("_").str[0]
    D.append(c)
D = pd.concat(D).sort_values("session").drop_duplicates("pid")
p1 = pd.read_csv("/home/vmiguel/Desktop/ABIDE/participants.tsv", sep="\t", na_values=["n/a", "-9999"])
p1 = pd.DataFrame({"pid": p1.participant_id, "asd": (p1.group.astype(str).str.upper().str.contains("ASD|AUT")).astype(int),
                   "age": p1.age, "male": (p1.sex.astype(str).str.upper().str.startswith("M")).astype(int), "site": p1.site})
p2 = pd.read_csv("/data/datasets/vmiguel/ABIDE2/ABIDEII_Composite_Phenotypic.csv", encoding="latin-1"); p2.columns = p2.columns.str.strip()
p2 = pd.DataFrame({"pid": "sub-" + p2.SUB_ID.astype(str), "asd": (p2.DX_GROUP == 1).astype(int),
                   "age": p2.AGE_AT_SCAN, "male": (p2.SEX == 1).astype(int), "site": p2.SITE_ID})
P = pd.concat([p1, p2]).drop_duplicates("pid")
X = D.merge(P, on="pid", how="inner").dropna(subset=["fd", "age"])
print(f"usable participants: {len(X)} (ASD {X.asd.sum()}, TDC {(X.asd == 0).sum()}), sites {X.site.nunique()} | "
      f"ABIDE I {(X.ds == 'I').sum()}, ABIDE II {(X.ds == 'II').sum()}")
print("per site (n, ASD):", X.groupby("site").asd.agg(['size', 'sum']).query("size >= 5").T.to_dict())
rng = np.random.default_rng(0)
S = pd.get_dummies(X.site, drop_first=True).to_numpy(float)
Z = np.column_stack([np.ones(len(X)), X.age, X.male, X.fd, S])


def tstat(y, a):
    M = np.column_stack([a, Z]); b, *_ = np.linalg.lstsq(M, y, rcond=None)
    r = y - M @ b; s2 = r @ r / (len(y) - M.shape[1]); cov = s2 * np.linalg.pinv(M.T @ M)
    return b[0] / np.sqrt(cov[0, 0]), b[0]


for col in ["r_neg", "r_deriv", "r_pos", "lag_neg", "csf_amp", "gbold_amp"]:
    y = X[col].to_numpy(float); a = X.asd.to_numpy(float)
    t0, b0 = tstat(y, a)
    perm = []
    for _ in range(5000):
        ap = a.copy()
        for s in X.site.unique():
            i = np.flatnonzero(X.site.to_numpy() == s); ap[i] = rng.permutation(ap[i])
        perm.append(tstat(y, ap)[0])
    p = (np.sum(np.abs(perm) >= abs(t0)) + 1) / 5001
    d = b0 / y.std()
    print(f"{col:9s} ASD {y[a == 1].mean():+.3f}  TDC {y[a == 0].mean():+.3f}  adjusted diff {b0:+.3f} ({d:+.2f} SD)  t {t0:+.2f}  p_perm {p:.4f}")
