#!/bin/bash
# Site-invariance test: ridge on siteproj:tangent+confounds (S200+Tian32, under 18), same protocol as the
# reference (CV 5x10 + leave-site-out, external I->II 10 repeats). Waits for the II->I runs to finish.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd; LOG=~/siteproj.log; A=~/miniconda3/envs/adni3val/bin/python
until tail -n 1 ~/ext21.log | grep -q EXT21_DONE; do sleep 120; done
D1=/data/datasets/vmiguel/abide_ts_v2; D2=/data/datasets/vmiguel/abide2_ts_v2
P1=$HOME/Desktop/ABIDE/participants.tsv; P2=/data/datasets/vmiguel/ABIDE2/participants_merged.tsv
X=/data/datasets/vmiguel/regqc_lists/over18.txt
B="--dataset abide --abide-dir $D1 $D2 --abide-participants $P1 $P2 --cohorts ABIDE-I ABIDE-II --atlas schaefer200tian32 --exclude-sessions $X --task asd_vs_tdc --features siteproj:tangent+confounds --model logreg --tag u18sp --threads-per-job 2 --jobs 3"
S="systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 -p CPUQuota=600% nice -n 5"
run() {
  for k in 1 2 3; do
    echo "=== $* attempt $k $(date -u +%H:%M)"
    $S $A -u scripts/run_experiment.py $B "$@" < /dev/null 2>&1 | grep --line-buffered -E "pooled auc|Error|Traceback"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    echo "failed; retry in 5 min"; sleep 300
  done
}
{
run --repeats 10 --leave-scanner-out
run --repeats 10 --external-test ABIDE-II
O=over18_asd_vs_tdc; R=schaefer200tian32_${O}_tangent-confounds_logreg_bp_u18; SP=schaefer200tian32_${O}_siteproj:tangent-confounds_logreg_bp_u18sp
echo "### CV and LSO: reference, siteproj"
for f in predictions.csv lso_predictions.csv; do
  $A scripts/ensemble_predictions.py "*_abide_ABIDE-I+ABIDE-II_$R" "*_abide_ABIDE-I+ABIDE-II_$SP" --file $f 2>&1 | grep -E "^\s+0\." | head -n 2
done
echo "### external I->II, paired vs reference"
$A scripts/compare_auc.py "*ext-ABIDE-II_$R" "*ext-ABIDE-II_$SP" --fuse 0+1 2>&1
} > $LOG 2>&1
echo "SITEPROJ_DONE $(date -u +%H:%M)" >> $LOG
