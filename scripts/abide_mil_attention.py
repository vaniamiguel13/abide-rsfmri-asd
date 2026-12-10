"""Attention-based multiple-instance learning over time (after the "key patches" / multi-scale attention
MIL idea): each scan is a bag of instantaneous brain states, the model learns which states matter.

Instances: LEiDA leading eigenvector of the phase-coherence matrix at every TR (232 ROIs,
schaefer200tian32, band-passed series), at several temporal scales (moving average over s TRs,
renormalised), each tagged with a one-hot scale code. Model: instance MLP (-> 64) -> gated attention
(Ilse et al. 2018) -> bag vector, concatenated with confounds (age, mean FD, sex, site one-hot) ->
logit. Class-balanced BCE, AdamW, random instance subsampling as augmentation. Epoch chosen on an
inner 1/7 split of the training subjects. Same CV splits as the tangent model (folds file), or
ABIDE I -> II with --external. Writes test probabilities per fold and the attention-weighted mean
state per class.

    python abide_mil_attention.py <folds.csv> <out_dir> [--repeats 0 1] [--external] [--scales 1 10]
"""
import argparse, copy, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
sys.path.insert(0, "src")
from abidefc.ingestion_abide import load_abide_cohorts
from abidefc.features import leading_eigenvectors

CACHE = "/data/datasets/vmiguel/mil/lev_u18.npz"


def load_bags(D):
    if os.path.exists(CACHE):
        z = np.load(CACHE, allow_pickle=True)
        if list(z["session"]) == list(D.session):
            return list(z["lev"])
    ds = load_abide_cohorts(["/data/datasets/vmiguel/abide_ts_v2", "/data/datasets/vmiguel/abide2_ts_v2"],
                            ["/home/vmiguel/Desktop/ABIDE/participants.tsv", "/data/datasets/vmiguel/ABIDE2/participants_merged.tsv"],
                            ["ABIDE-I", "ABIDE-II"], variant="bp", atlas="schaefer200tian32")
    pos = {s: i for i, s in enumerate(ds.manifest.session)}
    lev = [leading_eigenvectors(ds.timeseries[pos[s]]).astype(np.float32) for s in D.session]
    os.makedirs(os.path.dirname(CACHE), exist_ok=True)
    np.savez(CACHE, session=D.session.to_numpy(), lev=np.array(lev, dtype=object))
    return lev


def multiscale(v, scales):
    out = []
    for k, s in enumerate(scales):
        m = v if s == 1 else np.stack([v[i:i + s].mean(0) for i in range(0, len(v) - s + 1, max(1, s // 2))])
        m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-8)
        code = np.zeros((len(m), len(scales)), np.float32); code[:, k] = 1
        out.append(np.hstack([m, code]))
    return np.vstack(out).astype(np.float32)


class MIL(nn.Module):
    def __init__(self, d_in, d_conf, h=64, a=32, p=0.3):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, h), nn.ReLU())
        self.V, self.U, self.w = nn.Linear(h, a), nn.Linear(h, a), nn.Linear(a, 1)
        self.head = nn.Sequential(nn.Dropout(p), nn.Linear(h + d_conf, 1))

    def forward(self, x, mask, c):                       # x (B, N, d), mask (B, N) True = real instance
        hgt = self.enc(x)
        s = self.w(torch.tanh(self.V(hgt)) * torch.sigmoid(self.U(hgt))).squeeze(-1)
        att = torch.softmax(s.masked_fill(~mask, -1e9), dim=1)
        bag = (att.unsqueeze(-1) * hgt).sum(1)
        return self.head(torch.cat([bag, c], 1)).squeeze(-1), att


def batch(bags, ids, rng, dev, keep=1.0, max_n=None):
    xs = []
    for i in ids:
        b = bags[i]
        if keep < 1.0:
            b = b[rng.random(len(b)) < keep] if len(b) > 10 else b
        if max_n and len(b) > max_n:
            b = b[np.sort(rng.choice(len(b), max_n, replace=False))]
        xs.append(b)
    n = max(len(b) for b in xs); d = xs[0].shape[1]
    X = np.zeros((len(xs), n, d), np.float32); M = np.zeros((len(xs), n), bool)
    for k, b in enumerate(xs):
        X[k, :len(b)] = b; M[k, :len(b)] = True
    return torch.tensor(X, device=dev), torch.tensor(M, device=dev)


def confounds(D, tr):
    age, fd = D.age_at_scan.fillna(D.age_at_scan.iloc[tr].median()), D.mean_fd_power.fillna(D.mean_fd_power.iloc[tr].median())
    sites = sorted(D.scanner_manufacturer.iloc[tr].unique())
    C = np.column_stack([(age - age.iloc[tr].mean()) / age.iloc[tr].std(), (fd - fd.iloc[tr].mean()) / fd.iloc[tr].std(),
                         (D.sex == "Male").astype(float)] + [(D.scanner_manufacturer == s).astype(float) for s in sites])
    return C.astype(np.float32)


@torch.no_grad()
def predict(net, bags, ids, C, dev, rng):
    net.eval(); out, att = [], []
    for k in range(0, len(ids), 32):
        b = ids[k:k + 32]; x, m = batch(bags, b, rng, dev)
        lo, a = net(x, m, torch.tensor(C[b], device=dev)); out.append(lo.cpu().numpy())
        att += [(a[j, :m[j].sum()].cpu().numpy(), x[j, :m[j].sum()].cpu().numpy()) for j in range(len(b))]
    return np.concatenate(out), att


def train_eval(bags, y, g, C, tr, te, a, dev, seed):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    fi, vi = next(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(np.zeros(len(tr)), y[tr], g[tr]))
    fit, val = tr[fi], tr[vi]
    net = MIL(bags[0].shape[1], C.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    pw = torch.tensor((y[fit] == 0).sum() / (y[fit] == 1).sum(), device=dev)
    best, best_auc, bad = None, -1, 0
    for ep in range(a.epochs):
        net.train(); perm = rng.permutation(fit)
        for k in range(0, len(perm), a.batch):
            b = perm[k:k + a.batch]; x, m = batch(bags, b, rng, dev, keep=rng.uniform(0.5, 1.0), max_n=600)
            lo, _ = net(x, m, torch.tensor(C[b], device=dev))
            loss = F.binary_cross_entropy_with_logits(lo, torch.tensor(y[b], dtype=torch.float32, device=dev), pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
        va = roc_auc_score(y[val], predict(net, bags, val, C, dev, rng)[0])
        if va > best_auc + 1e-4:
            best_auc, best, bad = va, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= a.patience: break
    net.load_state_dict(best)
    p, att = predict(net, bags, te, C, dev, rng)
    return 1 / (1 + np.exp(-p)), best_auc, ep + 1, att


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folds_csv"); ap.add_argument("out_dir")
    ap.add_argument("--repeats", type=int, nargs="+", default=[0, 1]); ap.add_argument("--external", action="store_true")
    ap.add_argument("--scales", type=int, nargs="+", default=[1, 10])
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True); dev = "cuda"
    D = pd.read_csv(a.folds_csv)
    ds_meta = load_abide_cohorts(["/data/datasets/vmiguel/abide_ts_v2", "/data/datasets/vmiguel/abide2_ts_v2"],
                                 ["/home/vmiguel/Desktop/ABIDE/participants.tsv", "/data/datasets/vmiguel/ABIDE2/participants_merged.tsv"],
                                 ["ABIDE-I", "ABIDE-II"], variant="bp", atlas="schaefer200tian32").manifest.set_index("session")
    for c in ["age_at_scan", "mean_fd_power", "sex"]:
        D[c] = ds_meta[c].reindex(D.session).to_numpy()
    t0 = time.time(); lev = load_bags(D)
    bags = [multiscale(v, a.scales) for v in lev]
    print(f"{len(bags)} bags, median {int(np.median([len(b) for b in bags]))} instances, dim {bags[0].shape[1]} ({time.time() - t0:.0f}s)", flush=True)
    y, g = D.y.to_numpy(), D.subject_id.to_numpy()
    jobs = [("ext", np.flatnonzero(D.cohort == "ABIDE-I"), np.flatnonzero(D.cohort == "ABIDE-II"))] if a.external else \
        [(f"r{r}_f{k}", np.flatnonzero(D[f"fold_r{r}"] != k), np.flatnonzero(D[f"fold_r{r}"] == k)) for r in a.repeats for k in range(5)]
    states = {0: [], 1: []}
    for n, (name, tr, te) in enumerate(jobs):
        C = confounds(D, tr)
        p, va, ep, att = train_eval(bags, y, g, C, tr, te, a, dev, seed=100 + n)
        pd.DataFrame({"session": D.session.iloc[te].values, "y": y[te], "p_ASD": p}).to_csv(f"{a.out_dir}/pred_{name}.csv", index=False)
        for j, (w, x) in zip(te, att):
            states[y[j]].append((w[:, None] * x[:, :232]).sum(0))
        print(f"{name}: test AUC {roc_auc_score(y[te], p):.3f} (inner val {va:.3f}, {ep} epochs) [{n + 1}/{len(jobs)}] {time.strftime('%H:%M')}", flush=True)
    np.savez(f"{a.out_dir}/attended_states.npz", tdc=np.array(states[0]), asd=np.array(states[1]))
    P = pd.concat([pd.read_csv(f"{a.out_dir}/pred_{n}.csv") for n, *_ in jobs]).groupby("session").agg(y=("y", "first"), p=("p_ASD", "mean"))
    print(f"MIL pooled AUC {roc_auc_score(P.y, P.p):.3f}", flush=True)


if __name__ == "__main__":
    main()
