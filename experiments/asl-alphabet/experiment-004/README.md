# Experiment 004 — CNN without augmentation

**Status:** configured; training has not started.

## Objective

Compare the baseline CNN with all training augmentation disabled. Keep the dataset, split, architecture, and training settings the same as Experiment 003 Run 03, which used rotation only.

## Configuration

- Dataset: 1,000 square images per letter (A–Z), sampled with seed 42; 26,000 images total.
- Split: 700 train, 150 validation, and 150 internal test images per class (18,200 / 3,900 / 3,900 overall). Use the existing regenerated `data/processed/splits.csv`.
- Input: RGB, 128 × 128, scaled to [0, 1].
- CNN architecture: same three-block baseline used by Experiment 003.
- Augmentation: rotation 0, translation 0, zoom 0 (disabled).
- Optimizer: Adam, learning rate 0.001; sparse categorical cross-entropy; accuracy metric.
- Batch size: 64; epoch cap: 20; early stopping patience: 4 on validation accuracy; seed: 42.
- Checkpoint selection: highest validation accuracy. The internal test split remains untouched until model selection is complete.

## Results

To be recorded after training.

## Artifacts

- Notebook: [`notebooks/03_model_training.ipynb`](../../../notebooks/03_model_training.ipynb).
- Checkpoint: `models/asl-alphabet/experiment-004.keras` (local, gitignored).
- History: `outputs/metrics/asl-alphabet/experiment-004_history.csv` (local, gitignored).
- Summary: `outputs/metrics/asl-alphabet/experiment-004_summary.json` (local, gitignored).
