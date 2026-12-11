# AIC380 Lab Assignment 3 - Credit Card Fraud Detection (Baselines)

Modular, leakage-free pipeline with 4 baseline deep-learning models (MLP, Residual MLP, 1D-CNN, TabNet),
saved weights, and multi-metric benchmarking on the ULB Credit Card Fraud dataset.

## Run (Google Colab or local)
```bash
pip install -r requirements.txt          # in Colab, torch/numpy/pandas/sklearn are preinstalled: pip install pytorch-tabnet pyyaml
python -m src.data_pipeline              # M1: split + scaler + locked indices
python -m src.baselines.train_baselines  # M2: train 4 baselines, save best weights + manifest
python -m src.benchmark                  # M3: test-set multi-metric table, plots, gap-analysis facts
python -m src.verify_weights             # live-demo: reload all saved weights
```

## Layout
```
configs/config.yaml          seed, split ratios, hyperparameters, paths
src/data_pipeline.py         M1  cleaning, leakage-free splits, saved preprocessors
src/metrics.py               M3  shared multi-metric module (reuse in Lab 4)
src/baselines/               M2  models.py + train_baselines.py
src/benchmark.py             evaluates saved checkpoints on the test set
saved_models/preprocessors/  scaler.pkl, class_map.json, feature_names.json, split_indices.npz
saved_models/baselines/      baseline_<k>_<name>_best.pt
saved_models/weights_manifest.json
experiments/                 lab3_baselines_table.csv, learning curves, confusion matrices, PR curves
```

## Design decisions (put these in your report)
- **Split:** chronological 70/15/15 by `Time` (config: `split_strategy`; `stratified` also supported). Indices saved so Lab 4 reuses the identical test set.
- **No leakage:** the scaler is fitted on the training split only; engineered features are row-wise (log-amount, cyclic hour-of-day).
- **Imbalance:** `BCEWithLogitsLoss` with `pos_weight = sqrt(neg/pos)` (training split only). No resampling.
- **Threshold:** chosen on the validation set (max fraud-F1), then applied to the test set.
- **Early stopping / checkpoint:** validation PR-AUC, patience 10, best epoch saved.

## Git workflow
```bash
git init && git add . && git commit -m "Lab 3: <your role>"
git remote add origin <repo-url> && git push -u origin main
git tag v1.0-lab3 && git push origin v1.0-lab3
```
Every group member must commit their own part (rule 3 in the assignment).
