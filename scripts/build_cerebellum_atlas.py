"""Schaefer200 + Tian32 + 28 cerebellar lobules (FSL Cerebellum MNIfnirt maxprob thr25, 2 mm,
Diedrichsen 2009) in one label image: labels 1..232 unchanged, cerebellum as 233..260, only in
voxels the combined atlas leaves unlabelled. Same FSL MNI152 2 mm grid."""
import sys
import numpy as np
import nibabel as nib

base = nib.load(sys.argv[1])
cb = nib.load(sys.argv[2])
assert base.shape == cb.shape and np.allclose(base.affine, cb.affine), (base.shape, cb.shape)
b = np.asarray(base.dataobj).astype(np.int16)
c = np.asarray(cb.dataobj).astype(np.int16)
assert b.max() == 232 and c.max() == 28, (b.max(), c.max())
overlap = ((b > 0) & (c > 0)).sum()
out = b.copy()
m = (b == 0) & (c > 0)
n = np.bincount(c[m], minlength=29)[1:]
keep = [k + 1 for k in range(28) if n[k] >= 20]          # lobules too small at 2 mm are dropped
print("overlap voxels left to the base atlas:", overlap, "| voxels per lobule:", n.tolist())
print("dropped lobules (FSL index, 0-based):", [k for k in range(28) if n[k] < 20])
for new, old in enumerate(keep, start=233):
    out[m & (c == old)] = new
hdr = base.header.copy(); hdr.set_data_dtype(np.int16)
nib.save(nib.Nifti1Image(out, base.affine, hdr), sys.argv[3])
print("labels", len(np.unique(out)) - 1)
