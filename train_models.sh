#!/bin/bash
# Retrain every learned model from scratch: 3 GAT-based models (two, dfl, clf) x 5 seeds x 3 scenarios, with two
# DAgger iterations, for the label without the loss of the HO command (v4, v5, v7) and with it (v4c, v5c, v7c),
# then the DDQN baseline (ddqn.py), 5 seeds x 3 scenarios, without and with the loss of the HO command.
# Several hours on 2 CPU cores. The released models are the ones used in the paper.
cd "$(dirname "$0")"
L=train.log
J=(); for sd in 1 2 3 4 5; do for k in two dfl clf; do J+=("$k $sd"); done; done
run_pairs() {   # $1 = command prefix; runs the 15 jobs two at a time
  for ((i=0;i<${#J[@]};i+=2)); do
    OMP_NUM_THREADS=1 $1 ${J[i]} >> $L 2>&1 &
    if (( i+1 < ${#J[@]} )); then OMP_NUM_THREADS=1 $1 ${J[i+1]} >> $L 2>&1; fi
    wait
  done
}
for m in feddiff_ho_v4.py feddiff_ho_v5.py feddiff_ho_v7.py; do
  python3 $m data >> $L 2>&1
  run_pairs "python3 $m train"
  run_pairs "python3 $m dagger"
done
for s in s1 s2 s3; do
  python3 label_cmd.py $s data >> $L 2>&1
  run_pairs "python3 label_cmd.py $s train"
  run_pairs "python3 label_cmd.py $s dagger"
done
rm -f v4/params_ddqn_s?.pkl v5/params_ddqn_s?.pkl v7/params_ddqn_s?.pkl v4c/params_ddqn_s?.pkl v5c/params_ddqn_s?.pkl v7c/params_ddqn_s?.pkl
( CMD_FAIL=1 OMP_NUM_THREADS=1 ./run_ddqn.sh ) &
( CMD_FAIL=0 OMP_NUM_THREADS=1 ./run_ddqn.sh ) &
wait
echo TRAINDONE >> $L
