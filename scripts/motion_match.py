"""Motion-matched ABIDE I subsample: trim the highest-motion sessions of the group with higher mean FD
(Power) until ASD and TDC no longer differ (Mann-Whitney p >= 0.5). Writes the dropped sessions to
/data/datasets/vmiguel/abide_ts_v2/motion_matched_exclude.txt for --exclude-sessions."""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu
sys.path.insert(0, str(Path.home() / "abide-rsfmri-asd/src"))
from abidefc.ingestion_abide import load_abide
from abidefc.labels import TASKS, select

D = Path("/data/datasets/vmiguel/abide_ts_v2")
ds = load_abide(D, Path.home() / "Desktop/ABIDE/participants.tsv", "bp", atlas="schaefer200tian32")
idx, y = select(ds.manifest, TASKS["asd_vs_tdc"])
m = ds.manifest.iloc[idx].reset_index(drop=True).assign(y=y)
fd = m["mean_fd_power"].to_numpy()
print(f"before: n={len(m)} ASD {int(y.sum())} TDC {int((y == 0).sum())} | FD mean ASD {fd[y == 1].mean():.3f} "
      f"TDC {fd[y == 0].mean():.3f} | MW p={mannwhitneyu(fd[y == 1], fd[y == 0]).pvalue:.2g}")
keep = np.ones(len(m), bool)
while True:
    a, t = fd[keep & (y == 1)], fd[keep & (y == 0)]
    if mannwhitneyu(a, t).pvalue >= 0.5:
        break
    g = 1 if np.median(a) > np.median(t) else 0
    cand = np.flatnonzero(keep & (y == g))
    keep[cand[np.argmax(fd[cand])]] = False
a, t = fd[keep & (y == 1)], fd[keep & (y == 0)]
print(f"after:  n={keep.sum()} ASD {int((keep & (y == 1)).sum())} TDC {int((keep & (y == 0)).sum())} | "
      f"FD mean ASD {a.mean():.3f} TDC {t.mean():.3f} median {np.median(a):.3f}/{np.median(t):.3f} | "
      f"MW p={mannwhitneyu(a, t).pvalue:.2f} | dropped {int((~keep).sum())}")
(D / "motion_matched_exclude.txt").write_text("\n".join(m.loc[~keep, "session"]) + "\n")
print("->", D / "motion_matched_exclude.txt")
