#!/bin/bash
# FROZEN pool (11 Dec 2026, 24 models; last 6 added after the sub-band/shrinkage/pcorr/site runs).
# Fusion selection by LSO then CV over all subsets of the under-18 models; usage: selfus.sh <milattn CV tag> <prob|rank|zlogit>
cd ~/abide-rsfmri-asd
C=over18_asd_vs_tdc; T=tangent-confounds
S="systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 -p CPUQuota=200% nice -n 5"
OMP_NUM_THREADS=2 $S ~/miniconda3/envs/adni3val/bin/python scripts/select_fusion.py \
  schaefer200tian32_${C}_${T}_logreg_bp_u18 \
  schaefer400tian32_${C}_${T}_logreg_bp_u18atl \
  difumo256_${C}_${T}_logreg_bp_u18atl \
  schaefer200tian32_${C}_rtangent-confounds_logreg_bp_u18rt \
  schaefer200tian32_${C}_wbag_milattn_bp_u18milattn@schaefer200tian32_${C}_wbag_milattn_bp_$1 \
  schaefer200tian32_${C}_wbag_milmean_bp_u18milmean \
  basc122_${C}_${T}_logreg_bp_u18atl \
  schaefer200tian32_${C}_${T}_svm_bp_u18svm \
  schaefer200tian32_${C}_${T}_enet_bp_u18enet \
  schaefer200tian32_${C}_${T}_enetgrid_bp_u18enetgrid \
  schaefer200tian32_${C}_${T}_pcaenet_bp_u18pcaenet \
  schaefer200tian32_${C}_${T}_signlr_bp_u18signlr \
  schaefer200tian32_${C}_${T}_lowrank_bp_u18lowrankgpu \
  schaefer200tian32_${C}_${T}_proto_bp_u18proto \
  schaefer200tian32_${C}_${T}_logregsite_bp_u18logregsite \
  schaefer200tian32_${C}_tangentnode-confounds_logreg_bp_u18node \
  schaefer200tian32_${C}_tangent_logreg_bp_u18n \
  schaefer200tian32_${C}_confounds_logreg_bp_u18n \
  schaefer200tian32_${C}_siteproj:tangent-confounds_logreg_bp_u18sp \
  schaefer200tian32_${C}_${T}_logregsw_bp_u18sw \
  schaefer200tian32_${C}_tangent_s4-confounds_logreg_bp_u18sb \
  schaefer200tian32_${C}_tangent_s5-confounds_logreg_bp_u18sb \
  schaefer200tian32_${C}_rtangent10-confounds_logreg_bp_u18rs \
  schaefer400tian32_${C}_pcorroas-confounds_logreg_bp_u18pc \
  --top 10 --combine $2 --show 0+1+2+3 0+1+2+3+4 0+4 0+1+2 0+8 0+2+3+5+6+8+9+15
