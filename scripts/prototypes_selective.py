"""Prototypes and selective prediction for the 4-way+MIL fusion (after Barata et al.: prototype / CBIR
explanations, LNCS 2021 doi 10.1007/978-3-030-87199-4_52 and LNCS 2023 doi 10.1007/978-3-031-47401-9_5; and
abstention-aware decision support, Nat Med 2023 PMID 37501017).

1. Selective prediction by confidence (all protocols, saved predictions): keep the c% of sessions with the
   largest |p - 0.5| of the fused probability, c = 100..50; AUC and kept %ASD on the kept sessions.
2. Prototypes (external tests only, one fit per direction): S200+Tian32 tangent features fitted on the
   training cohort, standardised, PCA(100) fitted on training. For each test session: its 10 nearest training
   subjects (the prototypes shown to a clinician), their ASD share (kNN score) and the mean distance (how far the
   session is from anything seen in training). Reported: kNN AUC, agreement of the kNN vote with the fusion,
   and selective prediction keeping the c% NEAREST sessions instead of the most confident.
Random abstention is the reference (AUC on a random c% equals the full AUC in expectation).
Usage: python scripts/prototypes_selective.py"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from abidefc.features import make_features  # noqa: E402
from abidefc.ingestion_abide import load_abide_cohorts  # noqa: E402
from abidefc.labels import TASKS, select  # noqa: E402

RUNS = "data/derived/runs/"
O = "_over18_asd_vs_tdc_"
FUSION = ["schaefer200tian32" + O + "tangent-confounds_logreg_bp_u18", "schaefer400tian32" + O + "tangent-confounds_logreg_bp_u18atl",
          "difumo256" + O + "tangent-confounds_logreg_bp_u18atl", "schaefer200tian32" + O + "rtangent-confounds_logreg_bp_u18rt",
          "schaefer200tian32" + O + "wbag_milattn_bp_u18milattn"]
PROTOCOLS = {"CV 5x10": ("", "predictions.csv"), "LSO": ("", "lso_predictions.csv"),
             "ext I->II": ("ext-ABIDE-II_", "predictions.csv"), "ext II->I": ("ext-ABIDE-I_", "predictions.csv")}
COVER = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def load(pre, core, f):
    hits = sorted(h for h in glob.glob(f"{RUNS}*_abide_ABIDE-I+ABIDE-II_{pre}{core}") if os.path.exists(f"{h}/{f}"))
    return pd.read_csv(f"{hits[-1]}/{f}").set_index("session")


def fused(pre, f):
    ref = load(pre, FUSION[0], f)
    p = np.mean([load(pre, c, f).loc[ref.index, "p_ASD"].to_numpy() for c in FUSION], axis=0)
    return ref, p


def selective(y, s, order):
    """AUC and %ASD on the first c% of sessions in 'order' (most trusted first)."""
    out = []
    for c in COVER:
        k = order[: int(round(c * len(y)))]
        out.append(f"{c:.0%}: {roc_auc_score(y[k], s[k]):.3f} ({100 * y[k].mean():.0f}% ASD)")
    return "  ".join(out)


print("## 1. Selective prediction by confidence of the 4-way+MIL fusion")
for proto, (pre, f) in PROTOCOLS.items():
    ref, p = fused(pre, f)
    y = ref["y"].to_numpy().astype(int)
    print(f"  {proto:9s} {selective(y, p, np.argsort(-np.abs(p - 0.5)))}")

print("## 2. Prototypes (10 nearest training subjects, PCA-100 of S200+Tian32 tangent), external tests")
D = [Path("/data/datasets/vmiguel/abide_ts_v2"), Path("/data/datasets/vmiguel/abide2_ts_v2")]
P = [Path.home() / "Desktop/ABIDE/participants.tsv", Path("/data/datasets/vmiguel/ABIDE2/participants_merged.tsv")]
ds = load_abide_cohorts(D, P, ["ABIDE-I", "ABIDE-II"], variant="bp", atlas="schaefer200tian32")
idx, yall = select(ds.manifest, TASKS["asd_vs_tdc"])
drop = set(Path("/data/datasets/vmiguel/regqc_lists/over18.txt").read_text().split())
keep = ~ds.manifest["session"].iloc[idx].isin(drop).to_numpy()
idx, yall = idx[keep], yall[keep]
meta = ds.manifest.iloc[idx].reset_index(drop=True)
series = [ds.timeseries[i] for i in idx]
coh = meta["cohort"].to_numpy()
for test_coh, pre in (("ABIDE-II", "ext-ABIDE-II_"), ("ABIDE-I", "ext-ABIDE-I_")):
    tr, te = np.flatnonzero(coh != test_coh), np.flatnonzero(coh == test_coh)
    fx = make_features("tangent").fit([series[i] for i in tr], meta.iloc[tr])
    Xtr, Xte = fx.transform([series[i] for i in tr], meta.iloc[tr]), fx.transform([series[i] for i in te], meta.iloc[te])
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    pca = PCA(100, random_state=0).fit((Xtr - mu) / sd)
    Ztr, Zte = pca.transform((Xtr - mu) / sd), pca.transform((Xte - mu) / sd)
    # one prototype set per training SUBJECT (first session), so repeated sessions do not dominate
    first = pd.Series(tr).groupby(meta["subject_id"].to_numpy()[tr]).first().to_numpy()
    Zs, ys = Ztr[np.searchsorted(tr, first)], yall[first]
    d2 = (Zte ** 2).sum(1)[:, None] + (Zs ** 2).sum(1)[None] - 2 * Zte @ Zs.T
    nn = np.argsort(d2, axis=1)[:, :10]
    knn = ys[nn].mean(1)
    dist = np.sqrt(np.maximum(np.take_along_axis(d2, nn, 1), 0)).mean(1)
    ref, p = fused(pre, "predictions.csv")
    ses = meta["session"].to_numpy()[te]
    pos = ref.index.get_indexer(ses)
    assert (pos >= 0).all(), "test sessions missing from saved predictions"
    p, y = p[pos], ref["y"].to_numpy().astype(int)[pos]
    assert (y == yall[te]).all()
    agree = ((knn > 0.5) == (p > 0.5)).mean()
    print(f"  ext {test_coh:8s} {len(te)} test sessions, {len(ys)} training prototypes: kNN AUC {roc_auc_score(y, knn):.3f}, "
          f"fusion AUC {roc_auc_score(y, p):.3f}, kNN vote agrees with fusion {100 * agree:.0f}%")
    print(f"    keep nearest     {selective(y, p, np.argsort(dist))}")
    print(f"    keep confident   {selective(y, p, np.argsort(-np.abs(p - 0.5)))}")
