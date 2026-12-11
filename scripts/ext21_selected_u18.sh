#!/bin/bash
# II->I external runs for members of the frozen selected fusion that lacked them, then the Holm table.
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd; LOG=~/ext21sel.log
A=~/miniconda3/envs/adni3val/bin/python; T=~/miniconda3/envs/brainjepa/bin/python
D1=/data/datasets/vmiguel/abide_ts_v2; D2=/data/datasets/vmiguel/abide2_ts_v2
P1=$HOME/Desktop/ABIDE/participants.tsv; P2=/data/datasets/vmiguel/ABIDE2/participants_merged.tsv
X=/data/datasets/vmiguel/regqc_lists/over18.txt
C="--dataset abide --abide-dir $D1 $D2 --abide-participants $P1 $P2 --cohorts ABIDE-I ABIDE-II --exclude-sessions $X --task asd_vs_tdc --threads-per-job 2 --jobs 3 --external-test ABIDE-I --repeats 3"
S="systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 -p CPUQuota=600% nice -n 5"
run() {
  for k in 1 2 3; do
    echo "=== $* attempt $k $(date -u +%H:%M)"
    $S "$@" $C < /dev/null 2>&1 | grep --line-buffered -E "pooled auc|Error|Traceback"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    echo "failed; retry in 5 min"; sleep 300
  done
}
{
run $A -u scripts/run_experiment.py --atlas basc122 --features tangent+confounds --model logreg --tag u18atl
run $A -u scripts/run_experiment.py --atlas schaefer200tian32 --features tangent+confounds --model enet --tag u18enet
run $A -u scripts/run_experiment.py --atlas schaefer200tian32 --features tangentnode+confounds --model logreg --tag u18node
run $A -u scripts/run_experiment.py --atlas schaefer200tian32 --features siteproj:tangent+confounds --model logreg --tag u18sp
run $T -u scripts/run_experiment.py --atlas schaefer200tian32 --features wbag --model milmean --tag u18milmean
echo "### Holm table"
$A scripts/holm_external.py 2>&1
} > $LOG 2>&1
echo "EXT21SEL_DONE $(date -u +%H:%M)" >> $LOG
