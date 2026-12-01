# Handover-Benchmark-6G

Code, trained models and results of the paper

> H. Taleb, A. Ballout, K. Badereldine, and A. Medlej, "A Fair Benchmark of Multi-Criteria and Learning-Based Handover
> Schemes Against Tuned 3GPP Events for 6G Networks," submitted.

The paper compares eleven handover (HO) schemes under one protocol. All schemes share the same simulator,
candidate cells, failure model, tuning procedure and objective, and every scheme is compared with the
tuned A3 event on the same test episodes, with 95% confidence intervals.

## Contents

- A system-level simulator of the downlink with three scenarios:
  S1, a terrestrial network (7 macro cells and 12 small cells);
  S2, S1 with 4 UAV base stations and 2 LEO cells on a second carrier;
  S3, the edge of the terrestrial network (S2 without the east terrestrial cells and with one UAV).
- The HO schemes: A3, A2+A3, A5, A3 with a time condition, conditional handover (CHO), the A3 event
  with a frequency offset for the LEO carrier, entropy-weighted TOPSIS, velocity-adaptive TOPSIS, and
  three schemes based on GATv2 (two-stage GAT+TOPSIS, GAT classifier, GAT with a differentiable TOPSIS layer),
  and a double deep Q-network (DDQN) after K. Tan et al., IEEE Trans. Veh. Technol., 2022, trained with the
  same inputs and the same objective as the other schemes.
- The trained models of the learning-based schemes: 4 models (3 GAT-based and the DDQN) x 5 seeds x 3 scenarios,
  trained with and without the loss of the HO command (folders `v4c`, `v5c`, `v7c` and `v4`, `v5`, `v7`).
  The DDQN training curves are in `log_ddqn_s*.pkl`, and the pilot runs that fixed its loss and budget
  are in `ddqn_pilot/`.
- The results used in the paper (`results/`).

## Requirements

Python 3.10 or later with numpy, autograd and matplotlib (`pip install -r requirements.txt`).
No GPU is needed. The code was run with Python 3.13, numpy 2.5, autograd 1.9 and matplotlib 3.11.

## Reproduce the paper

```bash
./reproduce.sh
```

`reproduce.sh` rebuilds the training data, runs the benchmark with the final tuning grids, and writes the
tables (LaTeX), the figures and every number quoted in the paper into `outputs/`. It takes about
2 hours on 2 CPU cores. A clean run gives the same values as the paper. Only the decision times
change from run to run, since they are measured on the machine. A short check of S1 takes a few minutes:

```bash
QUICKB=1 LABEL=cmd python3 bench6.py s1
```

## From the paper to the code

| Paper item | Script | Output |
| --- | --- | --- |
| Tables V, VI, VII and IX, Figs. 3 and 4 | `bench6.py`, `bench6_summary.py`, `make_results.py` | `outputs/tab_*.tex`, `outputs/figures/` |
| Table VIII (frequency offset of the A3 event) | `a3_freq_offset.py` | `a3_freq_offset_s*.json` |
| CHO tuned with the signaling-aware objective | `cho_signaling.py` | `cho_signaling_s*.json` |
| CHO without the 3GPP limit of the preparation offset | `cho_retune.py` | `cho_retune_s*.json` |
| Grid-edge check of the tuning (Section V) | `edge_check.py`, `edge_check2.py` | `edge_check*_s*.json` |
| Figs. 1 and 2 | `make_figures.py` | `outputs/figures/` |
| DDQN baseline (training and numbers) | `ddqn.py`, `ddqn_net.py`, `run_ddqn.sh`, `v11_numbers.py` | `v*/params_ddqn_s*.pkl`, `outputs/v11_numbers.txt` |
| Numbers quoted in the text | `paper_numbers.py`, `v9_numbers.py`, `v11_numbers.py` | `outputs/*.txt` |
| Appendix B, Table XII and Fig. 5 (calibration against TR 38.901, clause 7.8.1) | `validation.py`, `make_figures.py calibration` | `validation/calibration_results.json`, `outputs/figures/fig_calibration.pdf` |

The two grid-edge scripts were run on the first, smaller grids, and they led to the final grids of
`bench6.py`. With the final grids, they find no change.

## Main files

- `feddiff_ho_pilot.py`, `feddiff_ho_v2.py`, `feddiff_ho_v3.py`: S1 channel, mobility, TOPSIS, GATv2 models,
  training and DAgger. The module names keep the name of the first version of the project.
- `feddiff_ho_v4.py`, `feddiff_ho_v5.py`, `feddiff_ho_v7.py`: label and scenarios S1, S2 (UAV and LEO) and S3.
- `label_cmd.py`: training label with the loss of the HO command (models `v4c`, `v5c`, `v7c`).
- `ddqn.py`, `ddqn_net.py`: the DDQN baseline (training in the simulator with the reward of the paper, and the Q-network).
- `rollout6.py`: HO execution, CHO, failure model and metrics. `bench.py`, `bench6.py`: the benchmark.
- `bench_summary.py`, `bench6_summary.py`: confidence intervals and paired differences.
- `validation.py`: large-scale calibration of the radio model against the 21 companies of 3GPP R1-165974
  (see `validation/README.md`).

## Retrain the models

```bash
./train_models.sh
```

This rebuilds the data, trains the three GAT-based schemes with five seeds, runs two DAgger
iterations, and trains the DDQN with five seeds, for the three scenarios and the two failure models. It takes several hours on 2 cores. The released
models are the ones used in the paper.

## License

MIT License, see `LICENSE`.
