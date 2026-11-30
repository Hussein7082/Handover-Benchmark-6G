#!/bin/bash
# Full rerun of every number of the paper from the released models (GAT-based schemes and DDQN), with the final grids.
# About 2 h on 2 cores. Steps:
#   1) training data (the two-stage scheme picks its TOPSIS weights on the validation part),
#   2) bench6.py: all schemes, default and tuned, main results, tail-aware objective, no command loss,
#   3) A3 event with a frequency offset, CHO tuned with J_sig, CHO without the -15 dB limit,
#   4) summaries, tables and figures (outputs/), and every number quoted in the paper,
#   5) the large-scale calibration of the radio model against 3GPP (Appendix B).
cd "$(dirname "$0")"
mkdir -p outputs/figures
export PAPER_DIR="$(pwd)/outputs"
L=reproduce.log
date >> $L
for s in s1 s2 s3; do python3 label_cmd.py $s data >> $L 2>&1; done    # v4c, v5c, v7c: command-loss label
python3 feddiff_ho_v4.py data >> $L 2>&1                               # v4: no command loss (S1)
python3 feddiff_ho_v5.py data >> $L 2>&1                               # v5: S2
python3 feddiff_ho_v7.py data >> $L 2>&1                               # v7: S3
echo DATADONE >> $L
( LABEL=cmd CMD_FAIL=1 python3 bench6.py s3 > bench_s3.log 2>&1
  LABEL=cmd CMD_FAIL=1 OBJ=tail python3 bench6.py s3 > bench_s3_tail.log 2>&1
  CMD_FAIL=0 python3 bench6.py s3 > bench_s3_nocmd.log 2>&1
  LABEL=cmd CMD_FAIL=1 python3 bench6.py s1 > bench_s1.log 2>&1 ) &
( LABEL=cmd CMD_FAIL=1 python3 bench6.py s2 > bench_s2.log 2>&1
  LABEL=cmd CMD_FAIL=1 OBJ=tail python3 bench6.py s2 > bench_s2_tail.log 2>&1
  CMD_FAIL=0 python3 bench6.py s2 > bench_s2_nocmd.log 2>&1
  LABEL=cmd CMD_FAIL=1 OBJ=tail python3 bench6.py s1 > bench_s1_tail.log 2>&1
  CMD_FAIL=0 python3 bench6.py s1 > bench_s1_nocmd.log 2>&1 ) &
wait
echo BENCHDONE >> $L
( LABEL=cmd python3 a3_freq_offset.py s2 > afo_s2.log 2>&1
  LABEL=cmd OBJ=tail python3 a3_freq_offset.py s2 > afo_s2_tail.log 2>&1
  CMD_FAIL=0 python3 a3_freq_offset.py s2 > afo_s2_nocmd.log 2>&1
  LABEL=cmd python3 cho_signaling.py s1 > chosig_s1.log 2>&1 ) &
( LABEL=cmd python3 a3_freq_offset.py s3 > afo_s3.log 2>&1
  LABEL=cmd OBJ=tail python3 a3_freq_offset.py s3 > afo_s3_tail.log 2>&1
  CMD_FAIL=0 python3 a3_freq_offset.py s3 > afo_s3_nocmd.log 2>&1
  LABEL=cmd python3 cho_signaling.py s2 > chosig_s2.log 2>&1
  LABEL=cmd python3 cho_signaling.py s3 > chosig_s3.log 2>&1 ) &
wait
echo AFODONE >> $L
python3 bench6_summary.py s1 s2 s3 > summary.log 2>&1
python3 bench6_summary.py s1 s2 s3 --tail >> summary.log 2>&1
python3 bench6_summary.py s1 s2 s3 --nocmd >> summary.log 2>&1
for s in s1 s2 s3; do LABEL=cmd CMD_FAIL=1 python3 cho_retune.py $s > cho_$s.log 2>&1; done
python3 make_results.py s1 s2 s3 >> $L 2>&1
FIG_DIR="$(pwd)/outputs/figures" python3 make_figures.py layout >> $L 2>&1
FIG_DIR="$(pwd)/outputs/figures" python3 make_figures.py trace >> $L 2>&1
python3 validation.py >> $L 2>&1                                  # large-scale calibration (TR 38.901, clause 7.8.1)
FIG_DIR="$(pwd)/outputs/figures" python3 make_figures.py calibration >> $L 2>&1
python3 paper_numbers.py > outputs/paper_numbers.txt 2>&1
python3 v9_numbers.py > outputs/v9_numbers.txt 2>&1
python3 v11_numbers.py > outputs/v11_numbers.txt 2>&1
date >> $L
echo ALLDONE >> $L
