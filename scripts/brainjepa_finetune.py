"""Fine-tune Brain-JEPA (UK Biobank-pretrained ViT-B) for ASD vs TDC on the exact CV folds of the
tangent model (folds file from bj_folds.py), or train on ABIDE I and test on ABIDE II (--external).

Input per session: the 450-ROI band-passed series (Tian S3 + Schaefer-400, 17-network order),
resampled to 2.205 s and z-scored over the whole matrix, as for the frozen embeddings.
Augmentation: every epoch each training session contributes one random 160-frame window
(mirror-padded if shorter). Test: logits averaged over up to 4 evenly spaced windows.
Model: pretrained encoder (drop path 0.1) -> mean over the 4500 tokens -> LayerNorm -> linear.
AdamW, encoder lr 5e-5 / head lr 1e-3, weight decay 0.05, cosine schedule with 1 warm-up
epoch, class-balanced BCE, bf16. Epoch selection on an inner validation split of the TRAINING
subjects only (1/7, subject-grouped, stratified); the test fold is never used for any choice.
Writes one CSV of test-fold probabilities per (repeat, fold).

    python brainjepa_finetune.py <folds.csv> <out_dir> --repeat 0 --folds 0 1 2 3 4 [--epochs 12]
    python brainjepa_finetune.py <folds.csv> <out_dir> --external
"""
import argparse, copy, inspect, os, sys, time, types

import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

REPO = os.path.expanduser("~/ext/Brain-JEPA"); sys.path.insert(0, REPO)
sys.modules["flash_attn"] = types.SimpleNamespace(flash_attn_qkvpacked_func=None)
import src.models.vision_transformer as vit  # noqa: E402

CK = REPO + "/logs/pretrained/BrainJEPA-Checkpoints/Pretraining/jepa-ep300.pth.tar"
TR_MODEL, T, N_ROI = 0.735 * 3, 160, 450


def sdpa_forward(self, x, return_attn=None):
    B, N, C = x.shape
    q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    x = F.scaled_dot_product_attention(q, k, v, scale=self.scale).transpose(1, 2).reshape(B, N, C)
    return self.proj_drop(self.proj(x)), None


vit.Attention.forward = sdpa_forward


def roi_order():
    p17 = np.loadtxt("/data/datasets/vmiguel/atlases/schaefer400_7N_to_17N.txt", dtype=int)
    return np.r_[np.arange(50), 50 + np.argsort(p17)]


def load_series(files):
    idx, out = roi_order(), []
    for f in files:
        z = np.load(f); x = z["ts_bp__bj450"].astype(np.float64)[idx]; tr = float(z["TR"])
        t_old = np.arange(x.shape[1]) * tr; t_new = np.arange(0, t_old[-1] + 1e-9, TR_MODEL)
        x = np.stack([np.interp(t_new, t_old, r) for r in x]); x = (x - x.mean()) / (x.std() + 1e-8)
        out.append(np.nan_to_num(x).astype(np.float16))
    return out


def crop(x, rng):
    n = x.shape[1]
    if n < T:
        return np.pad(x, ((0, 0), (0, T - n)), mode="reflect" if T - n < n else "wrap")
    s = rng.integers(0, n - T + 1); return x[:, s:s + T]


def windows(x):
    n = x.shape[1]
    if n < T:
        return [crop(x, None)]
    k = min(4, int(np.ceil(n / T)))
    return [x[:, s:s + T] for s in np.linspace(0, n - T, k).round().astype(int)]


class Net(nn.Module):
    def __init__(self, grad):
        super().__init__()
        kw = dict(img_size=(N_ROI, T), patch_size=16, in_chans=1, gradient_pos_embed=grad, attn_mode="normal", add_w="mapping")
        if "drop_path_rate" in inspect.signature(vit.VisionTransformer.__init__).parameters:
            kw["drop_path_rate"] = 0.1
        self.enc = vit.vit_base(**kw)
        sd = torch.load(CK, map_location="cpu", weights_only=True)["target_encoder"]
        print("load:", self.enc.load_state_dict({k.replace("module.", ""): v for k, v in sd.items()}, strict=True), flush=True)
        self.norm = nn.LayerNorm(768); self.head = nn.Linear(768, 1)
        nn.init.trunc_normal_(self.head.weight, std=0.01); nn.init.zeros_(self.head.bias)

    def forward(self, x):
        return self.head(self.norm(self.enc(x).mean(dim=1))).squeeze(-1)


@torch.no_grad()
def predict(net, X, dev, bs=8):
    net.eval(); out = []
    for x in X:
        w = torch.tensor(np.stack(windows(x)), dtype=torch.float32)[:, None].to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(torch.cat([net(w[i:i + bs]) for i in range(0, len(w), bs)]).float().mean().item())
    return np.array(out)


def train_eval(X, y, g, tr, te, a, grad, dev, seed):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    inner = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    fit_i, val_i = next(inner.split(np.zeros(len(tr)), y[tr], g[tr])); fit, val = tr[fit_i], tr[val_i]
    net = Net(grad).to(dev)
    enc_p = [p for n, p in net.named_parameters() if n.startswith("enc.")]
    head_p = [p for n, p in net.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr_enc}, {"params": head_p, "lr": a.lr_head}], weight_decay=0.05)
    steps_ep = int(np.ceil(len(fit) / a.batch)); total = steps_ep * a.epochs
    base = [a.lr_enc, a.lr_head]
    pos_w = torch.tensor((y[fit] == 0).sum() / max(1, (y[fit] == 1).sum()), device=dev)
    best, best_auc, step, hist = None, -1, 0, []
    for ep in range(a.epochs):
        net.train(); perm = rng.permutation(fit); t0 = time.time(); loss_sum = 0.0
        for b in range(0, len(perm), a.batch):
            ids = perm[b:b + a.batch]
            xb = torch.tensor(np.stack([crop(X[i], rng) for i in ids]), dtype=torch.float32)[:, None].to(dev)
            yb = torch.tensor(y[ids], dtype=torch.float32, device=dev)
            f = step / steps_ep
            mult = f if f < 1 else 0.5 * (1 + np.cos(np.pi * (step - steps_ep) / max(1, total - steps_ep)))
            for pg, lr in zip(opt.param_groups, base): pg["lr"] = lr * mult
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.binary_cross_entropy_with_logits(net(xb).float(), yb, pos_weight=pos_w)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); step += 1
            loss_sum += loss.item() * len(ids)
        pv = predict(net, [X[i] for i in val], dev); va = roc_auc_score(y[val], pv)
        hist.append((ep, loss_sum / len(fit), va))
        print(f"    epoch {ep + 1:2d}/{a.epochs} loss {loss_sum / len(fit):.3f} val AUC {va:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if va > best_auc:
            best_auc, best = va, copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
    net.load_state_dict(best)
    p = predict(net, [X[i] for i in te], dev)
    del net, opt; torch.cuda.empty_cache()
    return 1 / (1 + np.exp(-p)), best_auc, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folds_csv"); ap.add_argument("out_dir")
    ap.add_argument("--repeat", type=int, default=0); ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--external", action="store_true")
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr-enc", type=float, default=5e-5); ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--limit", type=int, default=None, help="debug: use only this many sessions")
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    D = pd.read_csv(a.folds_csv)
    if a.limit: D = D.sample(a.limit, random_state=0).reset_index(drop=True)
    dev = "cuda"
    t0 = time.time(); X = load_series(D.bj_file); print(f"loaded {len(X)} series in {time.time() - t0:.0f}s", flush=True)
    y, g = D.y.to_numpy(), D.subject_id.to_numpy()
    grad = torch.tensor(np.loadtxt(REPO + "/data/gradient_mapping_450.csv", delimiter=","), dtype=torch.float32)[None].to(dev)
    jobs = [("ext", np.flatnonzero(D.cohort == "ABIDE-I"), np.flatnonzero(D.cohort == "ABIDE-II"))] if a.external else \
        [(f"r{a.repeat}_f{k}", np.flatnonzero(D[f"fold_r{a.repeat}"] != k), np.flatnonzero(D[f"fold_r{a.repeat}"] == k)) for k in a.folds]
    for name, tr, te in jobs:
        out = os.path.join(a.out_dir, f"pred_{name}.csv")
        if os.path.exists(out):
            print("skip", name, "(done)"); continue
        print(f"== {name}: train {len(tr)} test {len(te)} {time.strftime('%H:%M')}", flush=True)
        p, va, hist = train_eval(X, y, g, tr, te, a, grad, dev, seed=1000 * a.repeat + len(name))
        auc = roc_auc_score(y[te], p) if len(np.unique(y[te])) == 2 else float("nan")
        pd.DataFrame({"session": D.session.iloc[te].values, "y": y[te], "p_ASD": p}).to_csv(out, index=False)
        pd.DataFrame(hist, columns=["epoch", "loss", "val_auc"]).to_csv(out.replace("pred_", "hist_"), index=False)
        print(f"== {name} done: best inner-val AUC {va:.3f}, test AUC {auc:.3f} {time.strftime('%H:%M')}", flush=True)


if __name__ == "__main__":
    main()
