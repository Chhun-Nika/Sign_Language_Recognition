# Experiment 001 — ASL Alphabet Dataset CNN baseline

**Purpose:** train the first CNN baseline on the ASL Alphabet Dataset using a reproducible, balanced sample of 500 images per A–Z class. This begins a separate experiment series for this dataset; the kapillondhe dataset runs are recorded under their own group.

## Data and input

- Source: `data/raw/ASL_Alphabet_Dataset/asl_alphabet_train/`.
- Selection: 500 randomly selected images per letter, seed 42; 13,000 images total.
- Split: 350 train, 75 validation, and 75 internal test images per letter (9,100 / 1,950 / 1,950 total).
- The source test directory and `del`, `nothing`, and `space` classes were excluded.
- Input: RGB, resized to 128 × 128 and scaled to `[0, 1]` by the TensorFlow input pipeline.

## Model and training settings

- CNN architecture: three convolution blocks with 32, 64, and 128 filters; 3 × 3 same-padded convolution, batch normalization, ReLU, and max pooling in each block; global average pooling; dropout 0.30; dense layer with 128 ReLU units; dropout 0.30; 26-unit softmax output.
- Training augmentation: random rotation, translation, and zoom; no horizontal flip.
- Optimizer: Adam, learning rate 0.001. Loss: sparse categorical cross-entropy. Metric: accuracy.
- Batch size: 64; requested epochs: 5; seed: 42; inverse-frequency class weights enabled.
- Checkpoint selection: highest validation accuracy.

## Results

| Epoch | Training accuracy | Training loss | Validation accuracy | Validation loss |
|---:|---:|---:|---:|---:|
| 1 | 4.97% | 3.2553 | 6.67% | 3.2633 |
| 2 | 8.31% | 3.1108 | 6.77% | 3.1985 |
| 3 | 11.16% | 2.9642 | 7.03% | 3.3912 |
| 4 | 14.79% | 2.8151 | 10.26% | 2.9799 |
| 5 | 17.25% | 2.6829 | 12.41% | 2.9338 |

Best validation accuracy was **12.41% at epoch 5**. The full internal test split has not yet been evaluated for this run.

## Interpretation

Accuracy improved over the five epochs but remained low; at epoch 5 it was 17.25% on training and 12.41% on validation, far below the 3.85% chance level only modestly. This run needs investigation before comparing model architectures. Check class-to-index consistency, label decoding, and sample predictions from each split first. Do not use the internal test split to tune the model.

## Artifacts and reproduction

- Training notebook: [`notebooks/03_model_training.ipynb`](../../../notebooks/03_model_training.ipynb).
- Split manifest: `data/processed/splits.csv` (generated locally by `02_preprocessing.ipynb`, ignored by Git).
- Training history: `outputs/metrics/asl-alphabet/experiment-001_history.csv` (local, ignored by Git).
- Summary: `outputs/metrics/asl-alphabet/experiment-001_summary.json` (local, ignored by Git).
- Selected checkpoint: `models/asl-alphabet/experiment-001.keras` (local, ignored by Git).
