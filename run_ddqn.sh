#!/bin/bash
# v11: train the DDQN baseline, 5 seeds per scenario, with (CMD_FAIL=1) or without (CMD_FAIL=0)
# the loss of the HO command. Usage: CMD_FAIL=1 ./run_ddqn.sh   (about 1.5 h on one core)
cd "$(dirname "$0")"
CF=${CMD_FAIL:-1}
for s in s1 s2 s3; do
  case $s in s1) D=v4;; s2) D=v5;; s3) D=v7;; esac
  [ "$CF" = "1" ] && D=${D}c
  for seed in 1 2 3 4 5; do
    if [ ! -f $D/params_ddqn_s$seed.pkl ]; then
      CMD_FAIL=$CF python3 ddqn.py $s train $seed > ddqn_${s}_cf${CF}_s$seed.log 2>&1
    fi
  done
done
echo DONE >> ddqn_cf${CF}.done
