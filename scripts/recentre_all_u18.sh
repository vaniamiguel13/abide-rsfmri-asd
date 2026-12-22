#!/bin/bash
# Priority 1 of the threshold plan: every ridge member re-centred per site (rtangent) and without the site one-hot.
# CV 5x2 (splits of repeats 0-1 of the 5x10 runs) + LSO only; the external tests are NOT run here, because the
# decision is taken in LSO. Tag u18rtns. Logs ~/rtns_*.log, end marker RTNS_DONE in ~/rtns.log.
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 PYTHONWARNINGS=ignore
cd ~/abide-rsfmri-asd; A=~/miniconda3/envs/adni3val/bin/python; D=/data/datasets/vmiguel
S="systemd-run --user --scope -q -p MemoryMax=22G -p MemorySwapMax=0 -p CPUQuota=900% nice -n 5"
run() {  # run <name> <atlas> <jobs> <dir1> <dir2>
  for k in 1 2 3; do
    echo "$1 attempt $k $(date -u +%H:%M)"
    $S $A -u scripts/run_experiment.py --dataset abide --abide-dir $D/$4 $D/$5 \
      --abide-participants ~/Desktop/ABIDE/participants.tsv $D/ABIDE2/participants_merged.tsv --cohorts ABIDE-I ABIDE-II \
      --exclude-sessions $D/regqc_lists/over18.txt --task asd_vs_tdc --atlas $2 --features rtangent+confoundsnosite \
      --model logreg --tag u18rtns --jobs $3 --threads-per-job 3 --repeats 2 --leave-scanner-out < /dev/null 2>&1 \
      | grep --line-buffered -E "pooled auc|Error|Traceback"
    [ "${PIPESTATUS[0]}" = 0 ] && return 0
    sleep 300
  done
}
run S400 schaefer400tian32 1 abide_ts_v2 abide2_ts_v2 > ~/rtns_s400.log 2>&1 &
run DiFuMo difumo256 3 abide_ts_difumo abide2_ts_difumo > ~/rtns_difumo.log 2>&1 &
( while pgrep -u "$USER" -f "scripts/logit_blocks.py" > /dev/null; do sleep 15; done
  run S200 schaefer200tian32 3 abide_ts_v2 abide2_ts_v2 ) > ~/rtns_s200.log 2>&1 &
wait
echo "RTNS_DONE $(date -u +%H:%M)" > ~/rtns.log
