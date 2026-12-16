# Experiment 002 — 20-epoch cap with early stopping

**Purpose:** continue the first ASL Alphabet Dataset baseline with a longer epoch cap to see whether training can improve beyond Experiment 001. This was a fresh training run with the same architecture, split manifest, seed, and optimizer settings; it did not resume Experiment 001 weights.

## Configuration

- Data: same 13,000 selected A–Z images and fixed split as Experiment 001 (350 train, 75 validation, 75 internal test per class).
- Input: RGB 128 × 128, scaled to [0, 1].
- CNN: three convolution blocks (32, 64, 128 filters), batch normalization, ReLU, max pooling; global average pooling; dropout; dense 128; dropout; 26-class softmax.
- Batch size: 64; requested maximum: 20 epochs; early stopping patience: 4; random seed: 42.
- Optimizer: Adam, learning rate 0.001. Loss: sparse categorical cross-entropy. Balanced class weights enabled.
- Checkpoint selection: best validation accuracy.

## Results

Training stopped after 10 epochs because validation accuracy did not improve for four consecutive epochs after its best value at epoch 6.

| Result | Value |
|---|---:|
| Best epoch | 6 |
| Best validation accuracy | 16.97% |
| Best validation loss | 2.8407 |
| Training accuracy at epoch 10 | 29.26% |
| Training loss at epoch 10 | 2.2100 |
| Completed / requested epochs | 10 / 20 |
| Internal test evaluation | Not performed |

Validation accuracy fluctuated substantially after epoch 6 (9.90% at epoch 7, 12.05% at epoch 8, 16.62% at epoch 9, and 12.26% at epoch 10). The selected checkpoint contains the epoch 6 weights.

## Interpretation

Training accuracy continued to rise while validation accuracy remained low and unstable. The gap suggests poor generalization, but the low training accuracy also shows the model has not learned the training set well yet. Before changing architecture or using the internal test split, inspect predictions and label-to-image alignment from the training and validation sets. This run does not establish a need to change the dataset or model layers by itself.

## Artifacts

- History: `outputs/metrics/asl-alphabet/experiment-002_history.csv` (local, gitignored).
- Summary: `outputs/metrics/asl-alphabet/experiment-002_summary.json` (local, gitignored).
- Best checkpoint: `models/asl-alphabet/experiment-002.keras` (local, gitignored).
- Notebook: [`notebooks/03_model_training.ipynb`](../../../notebooks/03_model_training.ipynb).
