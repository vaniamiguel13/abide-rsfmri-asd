"""Average the out-of-fold probabilities of several runs (e.g. one per atlas) and score the
ensemble with the same metrics and subject-level bootstrap as single runs.

Runs must share the cohort and CV seeds, so every session has an out-of-fold prediction from
each model (the folds are identical because the sample, labels and seeds are identical).

    python scripts/ensemble_runs.py --match "_abide_*_asd_vs_tdc_combat:tangent-confounds_logreg_bp" --name abide_multiatlas
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from abidefc.evaluation import bootstrap_ci, metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[], help="run ids")
    ap.add_argument("--match", default=None, help="glob over run ids (prefixed with *)")
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    runs = list(a.runs)
    if a.match:
        runs += sorted(fnmatch.filter([p.name for p in (ROOT / "data/derived/runs").iterdir()], "*" + a.match))
    preds = []
    for r in runs:
        d = pd.read_csv(ROOT / "data/derived/runs" / r / "predictions.csv")
        pcols = [c for c in d.columns if c.startswith("p_")]
        preds.append(d.set_index("session")[["subject_id", "y"] + pcols])
    common = sorted(set.intersection(*[set(p.index) for p in preds]))
    base = preds[0].loc[common]
    pcols = [c for c in base.columns if c.startswith("p_")]
    proba = np.mean([p.loc[common, pcols].to_numpy() for p in preds], axis=0)
    y = base["y"].to_numpy()
    classes = [c[2:] for c in pcols]
    groups = base["subject_id"].to_numpy()
    out = {"runs": runs, "n_sessions": len(common),
           "pooled": metrics(y, proba, classes),
           "pooled_ci95_subject_bootstrap": bootstrap_ci(y, proba, groups, classes)}
    for r, p in zip(runs, preds):
        out.setdefault("single_run_auc", {})[r] = metrics(y, p.loc[common, pcols].to_numpy(), classes).get("auc")
    d = ROOT / "reports/ensembles" / a.name
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"{a.name}: {len(runs)} runs, {len(common)} sessions, ensemble AUC {out['pooled'].get('auc'):.3f} "
          f"{out['pooled_ci95_subject_bootstrap'].get('auc')}")
    for r, v in out["single_run_auc"].items():
        print(f"  {v:.3f}  {r}")


if __name__ == "__main__":
    main()
