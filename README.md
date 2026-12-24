# Short-range fog forecasting at Irish airports from ERA5 reanalysis

Code for the IGARSS 2027 paper *Short-Range Fog Forecasting at Irish Airports from ERA5 Reanalysis*
(D. Majumder, K. Lee, S. Dev, M. Bertolotto).

A PyTorch implementation of the FogNet architecture (Kamangir et al., 2021) is trained on ERA5
reanalysis at the issue time to forecast fog at Cork (EICK) and Knock (EIKN) airports for lead
times of 0, 3, 6, 12 and 24 h. It is compared with climatology, persistence, a logistic regression
and a dew-point depression rule on the same samples, with day-block bootstrap intervals.

## Contents

| File | Purpose |
|---|---|
| `run_pipeline.sh` | Runs everything below for one configuration |
| `prepare_base_case_data.py` | ERA5 input cubes (32 x 32 patches, 35 predictors, 3 input times) and METAR fog labels |
| `src/` | FogNet model, data loading, training and evaluation |
| `summarize_runs.py` | Mean and spread over the seeds |
| `reference_baselines.py` | Persistence, logistic regression and dew-point rule |
| `bootstrap_ci.py` | Seed ensemble and day-block bootstrap intervals |
| `lead_summary.py` | Skill against lead time |
| `compare_runs.py` | Paired comparison of two runs on the same samples |
| `paper/make_figures.py` | Figures of the paper |

## Requirements

Linux with a CUDA GPU (training uses the Unix-only `resource` module). The results were produced
with Python 3.12 and PyTorch 2.11 (CUDA 12.8).

```
pip install -r requirements.txt
```

## Data

- **ERA5**: the N320 (about 31 km), 6-hourly ERA5 dataset in anemoi Zarr format
  (`aifs-ea-an-oper-0001-mars-n320-1979-2023-6h-v8`), read from an S3 bucket. It was provided
  through Met Éireann and is not redistributed here. Set `AWS_ACCESS_KEY_ID`,
  `AWS_SECRET_ACCESS_KEY`, `AWS_S3_ENDPOINT` and `AWS_S3_BUCKET` before running.
  ERA5 itself is freely available from the Copernicus Climate Data Store
  (https://cds.climate.copernicus.eu) on a regular latitude-longitude grid; for the N320
  dataset used here, contact the authors.
- **METAR**: downloaded automatically from the Iowa Environmental Mesonet.

Prepared cubes and labels are written to `data/`.

## Reproducing the paper

```
# Main run: leads 0, 6, 12 and 24 h, exact-time and +/-3 h window labels, seeds 1-3
bash run_pipeline.sh

# 3 h lead (exact-time labels only; uses the 0 h labels of the main run for persistence)
LEADS=3 FOG_WINDOWS=0 RUN_TAG=_lead3 bash run_pipeline.sh

# Figures
python paper/make_figures.py --run_dir runs/Run_<main> --lead3_dir runs/Run_<lead3>
```

The robustness check on the training choices repeats the main run with
`SELECT_BY=val_hss`, `SELECT_BY=val_hss CLASS_WEIGHTS=1` or `SELECT_BY=last`, and
`BENCHMARK_RUN=runs/Run_<main>` for the paired comparison.

Each run takes about 1.4 h per model on one GPU (24 models for the main run).

## Licence

CC0 1.0. See `LICENSE`.
