# Review Guide

## What to Read First
1. `README.md`
2. `drifting_features.py` (drifting feature detection logic)
3. `data_source.py` (generator loading + sampling abstraction)
4. `generate.py` (stream synthesis pipeline)
5. `sampling_from_source.py` and `structurer.py` (stream construction)

## Where Results Are
- Final tables/csv summaries: `results/`
- TSTR plots and summary tables: `results_tstr/`, `results_tstr_sklearn/`
- Drift plots: `plots/`, `stream_plots/`

## Notebook Layout
- Core notebooks: `notebooks/core/`
- Exploratory notebooks: `notebooks/exploratory/`

## Reproducibility Notes
- Kept original data/model artifact paths (`real_data`, `saved_generators`, `generated_data`, `results`) to avoid breaking scripts.
- `archive/` contains files that are not needed for understanding or reproducing the main reported pipeline.
