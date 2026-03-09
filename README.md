# Drift Simulation with Hidden Contexts

Streaming tabular data synthesis and drift simulation framework used for classification and regression experiments.

This repository contains:
- tabular generators (CTGAN, TVAE, CTAB-GAN, TabDDPM, Gaussian Copula, etc.)
- drift-feature selection (SHAP / Chatterjee)
- stream construction with abrupt/gradual/incremental/recurrent drift
- evaluation artifacts and plots used in experiments

## Source Data Included

`House8L`, `WISDM`, `ElecNoreNew`, `superconductivity`

## Environment Setup

```bash
conda env create -f new_drift_simu.yml
conda activate new_drift_simu
```

Python version in the environment file: `3.10.19`.

## Quick Start

Run the test script:

```bash
python archive/exploratory/test.py
```

## Outputs

Common output locations:
- generated CSVs and drift artifacts: `generated_data/`, `generated_datasets/`, `new_gen_datasets/`
- checkpoints: `exp_data/`, `saved_generators/`
- result tables: `results/`, `results_tstr/`, `results_tstr_sklearn/`
- plots: `plots/`, `stream_plots/`

## Notes

- This project did not provide generator training code, but pre-trained generators are included in `saved_generators/`.
- Users need to train their own generators if they want to use the code for other datasets.