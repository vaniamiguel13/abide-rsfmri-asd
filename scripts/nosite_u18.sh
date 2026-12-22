#!/bin/bash
# S200 ridge reference without the site one-hot (tag u18nosite): both external tests and CV 5x2 + LSO, in parallel.
# CV 5x2 uses the same splits as the reference run u18r2. Log ~/nosite.log, ends with NOSITE_DONE.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd; A=~/miniconda3/envs/adni3val/bin/python
S="systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 -p CPUQuota=900% nice -n 5"
run() {
  $S $A -u scripts/run_experiment.py --dataset abide --abide-dir /data/datasets/vmiguel/abide_ts_v2 /data/datasets/vmiguel/abide2_ts_v2 \
    --abide-participants ~/Desktop/ABIDE/participants.tsv /data/datasets/vmiguel/ABIDE2/participants_merged.tsv \
    --cohorts ABIDE-I ABIDE-II --exclude-sessions /data/datasets/vmiguel/regqc_lists/over18.txt --task asd_vs_tdc \
    --atlas schaefer200tian32 --features tangent+confoundsnosite --model logreg --tag u18nosite --jobs 3 --threads-per-job 3 "$@" \
    < /dev/null 2>&1 | grep --line-buffered -E "pooled auc|Error|Traceback" | sed "s/^/$* /"
}
{ run --repeats 3 --external-test ABIDE-II & sleep 5
run --repeats 3 --external-test ABIDE-I & sleep 5
run --repeats 2 --leave-scanner-out & wait; } > ~/nosite.log 2>&1
echo "NOSITE_DONE $(date -u +%H:%M)" >> ~/nosite.log
