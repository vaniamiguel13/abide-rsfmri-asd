#!/bin/bash
# Reverse external test: train on ABIDE II, test on ABIDE I (under-18), same models as the I->II fusion.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd; LOG=~/ext21.log
A=~/miniconda3/envs/adni3val/bin/python; T=~/miniconda3/envs/brainjepa/bin/python
D1=/data/datasets/vmiguel/abide_ts_v2; D2=/data/datasets/vmiguel/abide2_ts_v2
F1=/data/datasets/vmiguel/abide_ts_difumo; F2=/data/datasets/vmiguel/abide2_ts_difumo
P1=$HOME/Desktop/ABIDE/participants.tsv; P2=/data/datasets/vmiguel/ABIDE2/participants_merged.tsv
X=/data/datasets/vmiguel/regqc_lists/over18.txt
C="--dataset abide --abide-participants $P1 $P2 --cohorts ABIDE-I ABIDE-II --exclude-sessions $X --task asd_vs_tdc --threads-per-job 2 --jobs 3 --external-test ABIDE-I"
S="systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -p CPUQuota=600% nice -n 5"
run() {
  for k in 1 2 3; do
    echo "=== $* attempt $k $(date -u +%H:%M)"
    $S "$@" $C ${JOBS:+--jobs $JOBS} < /dev/null 2>&1 | grep --line-buffered -E "pooled auc|Error|Traceback"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    echo "failed; retry in 5 min"; sleep 300
  done
}
{
run $A -u scripts/run_experiment.py --abide-dir $D1 $D2 --atlas schaefer200tian32 --features tangent+confounds --model logreg --tag u18 --repeats 10
JOBS=1 run $A -u scripts/run_experiment.py --abide-dir $D1 $D2 --atlas schaefer400tian32 --features tangent+confounds --model logreg --tag u18atl --repeats 3
run $A -u scripts/run_experiment.py --abide-dir $F1 $F2 --atlas difumo256 --features tangent+confounds --model logreg --tag u18atl --repeats 3
run $A -u scripts/run_experiment.py --abide-dir $D1 $D2 --atlas schaefer200tian32 --features rtangent+confounds --model logreg --tag u18rt --repeats 3
run $T -u scripts/run_experiment.py --abide-dir $D1 $D2 --atlas schaefer200tian32 --features wbag --model milattn --tag u18milattn --repeats 3
E="*ext-ABIDE-I_"; O=over18_asd_vs_tdc
echo "### external II->I, paired vs S200 (0=S200 1=S400 2=DiFuMo 3=recentred 4=MIL attn)"
$A scripts/compare_auc.py "${E}schaefer200tian32_${O}_tangent-confounds_logreg_bp_u18" "${E}schaefer400tian32_${O}_tangent-confounds_logreg_bp_u18atl" \
  "${E}difumo256_${O}_tangent-confounds_logreg_bp_u18atl" "${E}schaefer200tian32_${O}_rtangent-confounds_logreg_bp_u18rt" \
  "${E}schaefer200tian32_${O}_wbag_milattn_bp_u18milattn" --fuse 0+1+2 0+1+2+3 0+1+2+3+4 2>&1
} > $LOG 2>&1
echo "EXT21_DONE $(date -u +%H:%M)" >> $LOG
