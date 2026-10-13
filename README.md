# PSPC: physics-structured probabilistic power curves

Experiment code for a physics-structured probabilistic power curve (PSPC) for wind turbines. PSPC learns a dimensionless power coefficient curve, converts it to power with the rotor diameter and rated power of each turbine, smooths it with the measured turbulence, adds a bounded site residual and calibrates split-conformal prediction bands. The code runs the benchmark of 18 tasks (random weeks, unseen turbines, seasonal shift, wind-range extrapolation and transfer between farms) against 21 baselines, together with the ablation, data efficiency, commissioning and sensitivity studies.

The repository contains code only. No data and no results are included.

## Contents

| File | Purpose |
|---|---|
| `src/prep.py` | Preprocesses the Kelmarsh and Penmanshiel SCADA data and applies the validity filter |
| `src/prep_alta.py` | Preprocesses the Altahullion SCADA data in the same way |
| `src/common.py` | Data loading, protocols P1 to P5, task construction, metrics and conformal helpers |
| `src/pspc.py` | The PSPC model (rotor model, turbulence convolution, operating-state gate, bounded residual, bands, recalibration) |
| `src/baselines.py` | The 21 baselines |
| `src/run_all_pspc_experiments.py` | Runs the main benchmark and the additional studies and writes one JSON line per run |
| `src/analyze.py` | Aggregates the JSON lines into tables, statistical tests and figure data |

## Requirements

Python 3.13 and the packages in `requirements.txt` (the versions listed are those used for the experiments).

```
pip install -r requirements.txt
```

## Data

Download the open SCADA data from Zenodo and place the files as follows.

| Farm | Source | Files expected under `data/` |
|---|---|---|
| Kelmarsh (2018) | https://doi.org/10.5281/zenodo.16807551 | `Kelmarsh_SCADA_2018_3084.zip`, `Kelmarsh_WT_static.csv` |
| Penmanshiel (2017) | https://doi.org/10.5281/zenodo.16807304 | `Penmanshiel_SCADA_2017_WT11-15_3115.zip`, `Penmanshiel_WT_static.csv` |
| Altahullion (2025 to 2026) | https://doi.org/10.5281/zenodo.19948235 | `altahullion/Altahullion_turbine_metadata.csv` and the contents of `turbine_data.zip` extracted to `altahullion/x/` (the code reads `altahullion/x/turbine_data/scada_df_ALTA2_20250904_20260301.parquet`) |

The TabPFN-v2 baseline runs offline from a local checkpoint. Place the TabPFN v2 regressor checkpoint released by Prior Labs at `data/tabpfn_ckpt/tabpfn-v2-regressor.ckpt`.

## Usage

Run all commands from the repository root.

```
# 1. preprocessing (writes data/proc/*.pkl)
mkdir -p data/proc
python3 src/prep.py
python3 src/prep_alta.py

# 2. main benchmark: 18 tasks x 10 seeds x (PSPC, 8 variants, 21 baselines)
python3 src/run_all_pspc_experiments.py main    --out results/main_s0.jsonl    --shard 0/2
python3 src/run_all_pspc_experiments.py main    --out results/main_s1.jsonl    --shard 1/2

# 3. additional studies
python3 src/run_all_pspc_experiments.py lc      --out results/lc_s0.jsonl      --shard 0/2   # data efficiency
python3 src/run_all_pspc_experiments.py lc      --out results/lc_s1.jsonl      --shard 1/2
python3 src/run_all_pspc_experiments.py fewshot --out results/fewshot_s0.jsonl --shard 0/2   # commissioning
python3 src/run_all_pspc_experiments.py fewshot --out results/fewshot_s1.jsonl --shard 1/2
python3 src/run_all_pspc_experiments.py sens    --out results/sens_s0.jsonl    --shard 0/2   # sensitivity
python3 src/run_all_pspc_experiments.py sens    --out results/sens_s1.jsonl    --shard 1/2

# 4. tables, statistical tests and figure data (writes paper_tables.txt and experiment_data.npy/.json)
python3 src/analyze.py
```

Each run appends one JSON line per task, seed and method and skips runs that are already present, so an interrupted job can be restarted with the same command. Shards can run in parallel. Each process is single-threaded.

A quick check on one task and seed:

```
python3 src/run_all_pspc_experiments.py main --out results_test/main.jsonl --tasks K-P1 --seeds 20 --methods PSPC IEC-Bin
```

## Method names

`PSPC` is the configuration reported in the paper. The ablation variants are `PSPC-noNondim` (no non-dimensional form), `PSPC-noTIconv` (no turbulence convolution), `PSPC-noResid` (no site residual), `PSPC-noDens` (no density normalization), `PSPC-residAll` (residual also applied at a new farm), `PSPC-unbounded` (no bound or support weight of the residual), `PSPC-noShape` (no Betz clamp or monotonicity penalty) and `PSPC-wideCutin` (wider cut-in transition).
