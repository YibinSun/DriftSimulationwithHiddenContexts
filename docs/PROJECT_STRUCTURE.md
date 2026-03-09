# Project Structure and Relevance

## Core (paper-relevant)
- Root scripts:
  - `generate.py`
  - `sampling_from_source.py`
  - `drifting_features.py`
  - `data_source.py`
  - `CTGAN.py`, `TVAE.py`, `DECI.py`
- Model code:
  - `model/`
  - `ctgan/`
  - `CTAB-GAN-Plus/` (third-party baseline implementation)
- Data/artifacts used in experiments:
  - `real_data/`, `converted_data/`
  - `saved_generators/`, `exp_data/`
  - `generated_data/`, `generated_datasets/`, `new_gen_datasets/`
  - `results/`, `results_tstr/`, `results_tstr_sklearn/`
  - `plots/`, `stream_plots/`

## Secondary (useful but not primary)
- `notebooks/core/` (analysis and workflow notebooks)
- `samples/`
- `new_drift_simu.yml`

## Archived as non-core
- `archive/cache/`: IDE/cache/runtime temporary files
- `archive/exploratory/`: test scripts and placeholder files not part of main pipeline
- `notebooks/exploratory/`: exploratory notebooks not required for main review flow

## Suggested Exclusions for Public/Archive Release
If you want a lightweight review package, exclude:
- `archive/`
- `exp_data/` (if too large; provide minimal subset instead)
- duplicate generated outputs you do not cite directly
- environment-specific files and caches
