# Solar ESN-CNN: code and audit scripts

Code and data-audit scripts for the paper "An ESN-CNN Framework for Solar Irradiation Prediction and Relative Photovoltaic Panel-Type Screening in Bangladesh Using Observed and Synthetically Extended NSRDB Data", prepared for submission to Engineering Reports (Wiley).

Repository: https://github.com/mahbubul-haq-bhuiyan/Solar_Radiation_ESN_CNN

## Contents

- `Solar_Radiation_ESN_CNN.ipynb`: the analysis code (22 cells, 11 code cells). It implements the 1-hour-ahead forecasting pipeline (input: past 24 hours, target: next hour), all seven models (ESN-CNN, ESN-only, CNN-only, DNN, LSTM, CNN-LSTM, TCN), the five-seed evaluation, climatology and persistence reference predictors, bootstrap confidence intervals and Diebold-Mariano tests, and the panel-type score. `FAST_DEMO = True` by default (Dhaka only, 1 year per split, 2 epochs, as a smoke test). Set it to `False` for the full run (train 2000-2010, validation 2011, test 2012-2014).
- `audit.py`: chunked audit of the data file (manuscript Table 2): row counts by year, 53 regions, solar zenith angle, clear-sky/all-sky ratio and GHI closure residual.
- `audit2.py`: target and feature ranges; panel-score scale-sensitivity check on raw and consistently scaled regional means (manuscript Table 7); climatology and 24-hour persistence reference predictors on the real held-out years 2012-2014 (manuscript Table 6, rows a). It reproduces climatology pooled RMSE 67.60 W/m2 and persistence-24h pooled RMSE 77.42 W/m2.
- `audit3.py`: synthetic year 2015 diagnostic (seed 42) following manuscript Algorithm 2, with climatology and generator-base predictors scored on it (manuscript Table 6, rows b).

## Data (GitHub Release asset)

`merged_output.csv` (6,881,616 hourly rows, 613 MB) is not tracked in the repository because of its size. Download it from the v1.0.0 GitHub Release asset `merged_output.1.csv`, then rename the downloaded file to `merged_output.csv`. It is the merged NSRDB SUNY-India product for Bangladesh, 2000-2014, covering 53 areas. The source data are available from the National Solar Radiation Database (https://nsrdb.nrel.gov/). Direct download: https://github.com/mahbubul-haq-bhuiyan/Solar_Radiation_ESN_CNN/releases/download/v1.0.0/merged_output.1.csv

Release page: https://github.com/mahbubul-haq-bhuiyan/Solar_Radiation_ESN_CNN/releases/tag/v1.0.0

Place `merged_output.csv` next to the scripts before running them. Each audit script reads `merged_output.csv` from its own folder, and the notebook path can be set with `DATA_PATH`.

## Requirements

- Python 3.12, pandas and numpy for the audit scripts.
- The notebook additionally needs TensorFlow 2.21 and scikit-learn. The full run (5 seeds x 7 models) needs about 4.5 GB of RAM in the plain notebook form. The manuscript results were produced with a streaming low-memory driver implementing the same data preparation and model protocol.
