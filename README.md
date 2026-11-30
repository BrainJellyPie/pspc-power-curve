# PSPC: physics-structured probabilistic power curves

Experiment code for a physics-structured probabilistic power curve (PSPC) for wind turbines. PSPC learns a dimensionless power coefficient curve, converts it to power with the rotor diameter and rated power of each turbine, smooths it with the measured turbulence, adds a bounded site residual and calibrates split-conformal prediction bands.

The code runs the benchmark of 18 tasks on three farms (random weeks, unseen turbines, seasonal shift, wind-range extrapolation and transfer between farms) and six transfers to two farms that serve only as targets, against 21 data-driven baselines and four physics-structured references. It also runs the ablation, sensitivity, data efficiency and commissioning studies, the monitoring studies (injected losses, detection delay, faulty commissioning, recalibration timing, weight of the recalibration prior), the documented upgrade at Hill of Towie and the site elevation study.

The repository contains code only. No data and no results are included.

## Contents

| File | Purpose |
|---|---|
| `src/prep.py` | Preprocesses the Kelmarsh and Penmanshiel SCADA data and applies the validity filter |
| `src/prep_alta.py` | Preprocesses the Altahullion SCADA data |
| `src/prep_smarteole.py` | Preprocesses the SMARTEOLE data (one-minute records aggregated to ten minutes) |
| `src/prep_hot.py` | Preprocesses the Hill of Towie data (2017 for the transfer tasks, October 2020 to June 2022 for the upgrade study) |
| `src/common.py` | Data loading, protocols P1 to P5, task construction, metrics and conformal helpers |
| `src/pspc.py` | The PSPC model (rotor model, turbulence convolution, operating-state gate, bounded residual, bands, recalibration) |
| `src/baselines.py` | The 21 baselines and the four physics-structured references (Cp bins, Cp spline, Cp GBDT, Saint-Drenan model) |
| `src/run_all_pspc_experiments.py` | Main benchmark, data efficiency, commissioning and sensitivity studies |
| `src/monitoring_studies.py` | Monitoring and recalibration studies: injected losses and window length, detection delay, faulty commissioning, recalibration timing, weight of the recalibration prior |
| `src/upgrade_study.py` | Documented aerodynamic upgrade of Hill of Towie T13 |
| `src/elev_sensitivity.py` | Sensitivity of the transfers to SMARTEOLE and Hill of Towie to the site elevation |
| `src/analyze.py` | Tables, statistical tests and figure data of the benchmark |
| `analysis/*.py` | Statistical analysis, Supplementary tables and figures of the studies (read `results/`, write `analysis/out/`) |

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
| SMARTEOLE (2020) | https://doi.org/10.5281/zenodo.7342466 | the extracted dataset folder `smarteole/SMARTEOLE-WFC-open-dataset/` (the code reads `SMARTEOLE_WakeSteering_SCADA_1minData.csv`) |
| Hill of Towie (2017, 2020 to 2022) | https://doi.org/10.5281/zenodo.14870023 | `hilloftowie/2017.zip`, `2020.zip`, `2021.zip`, `2022.zip` and `hilloftowie/Hill_of_Towie_turbine_metadata.csv` |

The TabPFN-v2 baseline runs offline from a local checkpoint. Place the TabPFN v2 regressor checkpoint released by Prior Labs at `data/tabpfn_ckpt/tabpfn-v2-regressor.ckpt`.

## Usage

Run all commands from the repository root.

```
# 1. preprocessing (writes data/proc/*.pkl)
mkdir -p data/proc
python3 src/prep.py
python3 src/prep_alta.py
python3 src/prep_smarteole.py
python3 src/prep_hot.py 2017
python3 src/prep_hot.py 2020 2021 2022 aero from:2020-10-01 to:2022-07-01

# 2. main benchmark: 18 tasks x 10 seeds x (PSPC, variants, baselines, references)
python3 src/run_all_pspc_experiments.py main    --out results/main_s0.jsonl    --shard 0/2
python3 src/run_all_pspc_experiments.py main    --out results/main_s1.jsonl    --shard 1/2

# 3. transfers to the new target farms (SMARTEOLE and Hill of Towie)
python3 src/run_all_pspc_experiments.py main    --out results/newsite_s0.jsonl --shard 0/2 --tasks 'K>S-P4' 'P>S-P4' 'A>S-P4' 'K>H-P4' 'P>H-P4' 'A>H-P4'
python3 src/run_all_pspc_experiments.py main    --out results/newsite_s1.jsonl --shard 1/2 --tasks 'K>S-P4' 'P>S-P4' 'A>S-P4' 'K>H-P4' 'P>H-P4' 'A>H-P4'

# 4. data efficiency, commissioning (twelve transfers) and sensitivity
python3 src/run_all_pspc_experiments.py lc      --out results/lc_s0.jsonl      --shard 0/2
python3 src/run_all_pspc_experiments.py lc      --out results/lc_s1.jsonl      --shard 1/2
python3 src/run_all_pspc_experiments.py fewshot --out results/fewshot_s0.jsonl --shard 0/2 --ext_tasks 'K>P-P4' 'P>K-P4' 'K>A-P4' 'P>A-P4' 'A>K-P4' 'A>P-P4' 'K>S-P4' 'P>S-P4' 'A>S-P4' 'K>H-P4' 'P>H-P4' 'A>H-P4' --methods PSPC Cp-Bins Cp-Spline Cp-GBDT SD-Spec TabPFN-v2 GPR CatBoost XGB+phys LGBM+phys IEC-Bin Logistic5
python3 src/run_all_pspc_experiments.py fewshot --out results/fewshot_s1.jsonl --shard 1/2 --ext_tasks 'K>P-P4' 'P>K-P4' 'K>A-P4' 'P>A-P4' 'A>K-P4' 'A>P-P4' 'K>S-P4' 'P>S-P4' 'A>S-P4' 'K>H-P4' 'P>H-P4' 'A>H-P4' --methods PSPC Cp-Bins Cp-Spline Cp-GBDT SD-Spec TabPFN-v2 GPR CatBoost XGB+phys LGBM+phys IEC-Bin Logistic5
python3 src/run_all_pspc_experiments.py sens    --out results/sens_s0.jsonl    --shard 0/2
python3 src/run_all_pspc_experiments.py sens    --out results/sens_s1.jsonl    --shard 1/2

# 5. monitoring studies
python3 src/monitoring_studies.py det     --out results/det_s0.jsonl     --shard 0/2
python3 src/monitoring_studies.py det     --out results/det_s1.jsonl     --shard 1/2
python3 src/monitoring_studies.py delay   --out results/delay_s0.jsonl   --shard 0/2
python3 src/monitoring_studies.py delay   --out results/delay_s1.jsonl   --shard 1/2
python3 src/monitoring_studies.py fsfault --out results/fsfault_s0.jsonl --shard 0/2
python3 src/monitoring_studies.py fsfault --out results/fsfault_s1.jsonl --shard 1/2
python3 src/monitoring_studies.py fstime  --out results/fstime_s0.jsonl  --shard 0/2
python3 src/monitoring_studies.py fstime  --out results/fstime_s1.jsonl  --shard 1/2
for st in det delay fsfault fstime; do python3 src/monitoring_studies.py $st --out results/${st}_sd.jsonl --methods SD-Spec; done
python3 src/monitoring_studies.py prior   --out results/prior_s0.jsonl   --shard 0/2
python3 src/monitoring_studies.py prior   --out results/prior_s1.jsonl   --shard 1/2

# 6. documented upgrade and site elevation
python3 src/upgrade_study.py --out results/upgrade_s0.jsonl --seeds 20 21 22
python3 src/elev_sensitivity.py --out results/elev.jsonl --offsets 150 300

# 7. analysis, Supplementary tables and figures (writes analysis/out/)
python3 src/analyze.py
python3 analysis/benchmark_analysis.py
python3 analysis/benchmark_analysis.py results analysis/out/newsite 'newsite_s*.jsonl'
python3 analysis/studies_analysis.py
python3 analysis/upgrade_analysis.py
python3 analysis/upgrade_anemometer.py
python3 analysis/table_refs.py
python3 analysis/make_sup_core_tables.py
python3 analysis/make_sup_tables.py
for f in fig2_benchmark_overview fig3_transfer fig4_references fig5_extrapolation fig6_mechanism fig7_uncertainty_detection fig8_data_efficiency fig9_detection fig10_upgrade; do python3 analysis/$f.py; done
```

Each run appends one JSON line per task, seed and method and skips runs that are already present, so an interrupted job can be restarted with the same command. Shards can run in parallel. Each process is single-threaded.

A quick check on one task and seed:

```
python3 src/run_all_pspc_experiments.py main --out results_test/main.jsonl --tasks K-P1 --seeds 20 --methods PSPC IEC-Bin
```

## Figures and tables

The analysis scripts read `results/` and write to `analysis/out/`. Figure 1 is a schematic and is not drawn by the code.

| Output | Script | Written to `analysis/out/` |
|---|---|---|
| Figure 2 | `analysis/fig2_benchmark_overview.py` | `fig2_benchmark_overview.pdf` |
| Figure 3 | `analysis/fig3_transfer.py` | `fig3_transfer.pdf` |
| Figure 4 | `analysis/fig4_references.py` | `fig4_references.pdf` |
| Figure 5 | `analysis/fig5_extrapolation.py` | `fig5_extrapolation.pdf` |
| Figure 6 | `analysis/fig6_mechanism.py` | `fig6_mechanism.pdf` |
| Figure 7 | `analysis/fig7_uncertainty_detection.py` | `fig7_uncertainty_detection.pdf` |
| Figure 8 | `analysis/fig8_data_efficiency.py` | `fig8_data_efficiency_commissioning.pdf` |
| Figure 9 | `analysis/fig9_detection.py` | `fig9_detection.pdf` |
| Figure 10 | `analysis/fig10_upgrade.py` | `fig10_upgrade.pdf` |
| Table 7 | `analysis/table_refs.py` | `table_refs.tex` |
| Supplementary benchmark tables | `analysis/make_sup_core_tables.py` | `tables_core.tex` |
| Supplementary tables of the additional studies | `analysis/make_sup_tables.py` | `tables_studies.tex` |

Figures 9 and 10 and the Supplementary tables of the additional studies use the files that `benchmark_analysis.py`, `studies_analysis.py` and `upgrade_analysis.py` write, so these run first, in the order of step 7.

## Method names

`PSPC` is the configuration reported in the paper. The variants are `PSPC-noNondim` (no non-dimensional form), `PSPC-noTIconv` (no turbulence convolution), `PSPC-noResid` (no site residual), `PSPC-noDens` (no density normalization), `PSPC-residAll` (residual also applied at an unseen farm), `PSPC-unbounded` (no bound or support weight of the residual), `PSPC-noShape` (no Betz clamp or monotonicity penalty), `PSPC-wideCutin` (wider cut-in transition), `PSPC-tempW` (support weight also on the ambient temperature) and `PSPC-mondrian` (conformal quantile per operating region). The physics-structured references are `Cp-Bins`, `Cp-Spline`, `Cp-GBDT` and `SD-Spec` (the parametric model of Saint-Drenan et al., implemented from the published description).
