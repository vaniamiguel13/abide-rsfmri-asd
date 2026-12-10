"""Frozen Brain-JEPA (ViT-B, UK Biobank pre-training) embeddings for ABIDE scans.

Input per scan: the 450-ROI band-passed series (ts_bp__bj450: Tian S3 then Schaefer-400). The
series is resampled to the model's sampling (0.735 s x 3 = 2.205 s, as in the authors'
downsampled clips), z-scored over the whole matrix (the authors' use_normalization), and cut
into 160-frame windows (up to 4, evenly spaced; scans shorter than 160 frames are mirror-padded).
The encoder output (4500 tokens = 450 ROIs x 10 time patches, 768-d) is averaged over tokens and
windows -> one 768-d vector per scan. Nothing is trained, so the vectors cannot leak labels.

    python bj_embed.py <per_scan dir> <out.npz> --ckpt <jepa-ep300.pth.tar> [--order sub7|sub17|cort7|cort17]
"""
import argparse
import glob
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

REPO = os.path.expanduser("~/ext/Brain-JEPA")
sys.path.insert(0, REPO)
sys.modules["flash_attn"] = types.SimpleNamespace(flash_attn_qkvpacked_func=None)  # not used
import src.models.vision_transformer as vit  # noqa: E402

TR_MODEL, T, N_ROI = 0.735 * 3, 160, 450


def sdpa_forward(self, x, return_attn=None):          # same maths as attn_mode='normal'
    B, N, C = x.shape
    q, k, v = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
    x = F.scaled_dot_product_attention(q, k, v, scale=self.scale).transpose(1, 2).reshape(B, N, C)
    return self.proj_drop(self.proj(x)), None


vit.Attention.forward = sdpa_forward


def reorder(order):
    """Index into our columns (Tian 1-50, Schaefer 7N 51-450) giving the model's ROI order."""
    p17 = np.loadtxt("/data/datasets/vmiguel/atlases/schaefer400_7N_to_17N.txt", dtype=int)  # 7N k -> 17N label
    cort7 = np.arange(50, 450)
    cort17 = 50 + np.argsort(p17)          # position j in 17N order <- 7N parcel with label j+1
    sub = np.arange(50)
    return {"sub7": np.r_[sub, cort7], "sub17": np.r_[sub, cort17],
            "cort7": np.r_[cort7, sub], "cort17": np.r_[cort17, sub]}[order]


def windows(x, tr):
    t_old = np.arange(x.shape[1]) * tr
    t_new = np.arange(0, t_old[-1] + 1e-9, TR_MODEL)
    x = np.stack([np.interp(t_new, t_old, r) for r in x])
    x = (x - x.mean()) / (x.std() + 1e-8)
    n = x.shape[1]
    if n < T:
        x = np.pad(x, ((0, 0), (0, T - n)), mode="reflect" if T - n < n else "wrap")
        return [x]
    k = min(4, int(np.ceil(n / T)))
    return [x[:, s:s + T] for s in np.linspace(0, n - T, k).round().astype(int)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan_dir"); ap.add_argument("out")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--order", default="sub17")
    ap.add_argument("--key", default="ts_bp__bj450")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--per-roi", default=None,
                    help="also save one 768-d vector per ROI (mean over time patches and windows) "
                         "as float16 (n_scans, 450, 768) .npy; rows follow the sessions of <out>")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    grad = torch.tensor(np.loadtxt(os.path.join(REPO, "data/gradient_mapping_450.csv"), delimiter=","),
                        dtype=torch.float32)[None].to(dev)
    enc = vit.vit_base(img_size=(N_ROI, T), patch_size=16, in_chans=1, gradient_pos_embed=grad,
                       attn_mode="normal", add_w="mapping")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    sd = {k.replace("module.", ""): v for k, v in ck["target_encoder"].items()}
    print("load:", enc.load_state_dict(sd, strict=True), flush=True)
    enc.eval().to(dev)
    idx = reorder(a.order)
    files = sorted(glob.glob(os.path.join(a.scan_dir, "*.npz")))[:a.limit]
    names, embs, nwin, rois = [], [], [], []
    for i, f in enumerate(files, 1):
        z = np.load(f)
        if a.key not in z.files:
            continue
        x = z[a.key].astype(np.float64)[idx]
        ws = windows(x, float(z["TR"]))
        xb = torch.tensor(np.stack(ws), dtype=torch.float32)[:, None].to(dev)
        with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            tok = enc(xb).float()                                   # (windows, 450*10, 768)
            per_roi = tok.reshape(tok.shape[0], N_ROI, -1, tok.shape[-1]).mean(dim=(0, 2))
            h = per_roi.mean(dim=0)
        if a.per_roi:
            rois.append(per_roi.cpu().numpy().astype(np.float16))
        names.append(os.path.basename(f)[:-4]); embs.append(h.cpu().numpy()); nwin.append(len(ws))
        if i % 200 == 0:
            print(f"{i}/{len(files)}", flush=True)
    if a.per_roi:
        np.save(a.per_roi, np.stack(rois))
    np.savez(a.out, session=np.array(names), emb=np.array(embs, dtype=np.float32), n_windows=np.array(nwin))
    print(f"FINISHED {len(names)} scans, emb {np.array(embs).shape}, windows median {np.median(nwin)}", flush=True)


if __name__ == "__main__":
    main()
