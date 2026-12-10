"""Brain-JEPA 450-ROI atlas: Tian Scale III subcortex (labels 1-50) followed by Schaefer-400
(7-network order, labels 51-450), FSL MNI152 2 mm. Voxels in both keep the Tian label.
Also writes the permutation from 7-network to 17-network order (same parcels, renumbered)."""
import nibabel as nib
import numpy as np

A = "/data/datasets/vmiguel/atlases/"
D = "/home/vmiguel/ext/atlas_dl/"
s7 = nib.load(A + "Schaefer2018_400Parcels_7Networks_order_FSLMNI152_2mm.nii.gz")
s17 = np.asarray(nib.load(D + "Schaefer400_17.nii.gz").dataobj).astype(int)
t = np.rint(np.asarray(nib.load(D + "Tian_S3_3T.nii").dataobj)).astype(int)
a7 = np.asarray(s7.dataobj).astype(int)
assert a7.shape == t.shape == s17.shape, (a7.shape, t.shape, s17.shape)
assert t.max() == 50 and a7.max() == 400
out = np.where(a7 > 0, a7 + 50, 0)
print("overlap voxels Tian/Schaefer:", int(((t > 0) & (a7 > 0)).sum()))
out = np.where(t > 0, t, out).astype(np.int16)
img = nib.Nifti1Image(out, s7.affine, s7.header); img.set_data_dtype(np.int16)
nib.save(img, A + "BrainJEPA450_Tian50_Schaefer400_7N_2mm.nii.gz")
print("labels present:", len(np.unique(out)) - 1)
# 7N label -> 17N label by majority voxel overlap
perm = np.zeros(400, int)
for k in range(1, 401):
    v = s17[a7 == k]; v = v[v > 0]
    perm[k - 1] = np.bincount(v).argmax()
assert len(set(perm)) == 400
np.savetxt(A + "schaefer400_7N_to_17N.txt", perm, fmt="%d")
print("7N->17N permutation saved; first 10:", perm[:10])
