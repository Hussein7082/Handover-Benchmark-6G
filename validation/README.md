# Large-scale calibration of the radio model

`validation.py` runs the calibration drop of 3GPP TR 38.901, clause 7.8.1 (Table 7.8-1), for UMa and
UMi-street canyon at 6 GHz. The NLoS path loss is the function `pathloss()` of the simulator
(`feddiff_ho_pilot.py`). The script compares the CDFs of the coupling gain, the geometry (SINR) and the
SIR with the results of the 21 companies in the 3GPP contribution R1-165974 (RAN1 #85, Nanjing, May 2016).

Files:

- `r1_165974_uma_umi_6ghz.json`: mean, minimum and maximum of the 21 companies at the percentiles 0 to 100,
  for UMa and UMi at 6 GHz. These values are taken from the file `verify/data/r1_165974.csv` of
  HandoverLab (https://github.com/mjs19971997/handoverlab, doi: 10.5281/zenodo.23409131), which
  digitized them from R1-165974. HandoverLab is distributed under the MIT License,
  Copyright (c) 2026 Mostafa Jalili Sanjarani and Yasser Elmi Sola.
- `calibration_results.json`: the simulator against the companies at the percentiles 5, 10, ..., 95
  (written by `validation.py`).
- `calibration_samples.npz`: the samples used by `make_figures.py calibration` (written by
  `validation.py`, not tracked).

Run: `python3 validation.py`, then `python3 make_figures.py calibration`.
