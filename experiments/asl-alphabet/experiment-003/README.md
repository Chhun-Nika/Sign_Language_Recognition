# Experiment 003 — square-image CNN baseline

**Status:** planned; training has not started.

## Objective

Train the existing CNN baseline using a balanced sample of square A–Z images. This run follows Experiments 001 and 002 for the ASL Alphabet Dataset and tests the updated preprocessing choice.

## Planned data

- Source: `data/raw/ASL_Alphabet_Dataset/asl_alphabet_train/` only.
- Exclude non-square images, the source test directory, and `del`, `nothing`, and `space`.
- Randomly select 700 square images per letter with seed 42 (18,200 total).
- Split each class into 490 training, 105 validation, and 105 internal test images (12,740 / 2,730 / 2,730 overall).
- Input: RGB 128 × 128, float32 scaled to [0, 1].
- Before training, rerun `notebooks/02_preprocessing.ipynb` and confirm the manifest has the expected counts.

## Planned model and training settings

- Existing three-block CNN: 32, 64, and 128 convolution filters; batch normalization, ReLU, and max pooling; global average pooling; dropout 0.30; dense 128; dropout 0.30; 26-class softmax.
- Augmentation: rotation, translation, and zoom as defined in `src/asl_recognition/model.py`.
- Optimizer: Adam, learning rate 0.001; sparse categorical cross-entropy; accuracy metric.
- Batch size: 64; maximum epochs: 20; early stopping patience: 4; seed: 42.
- Checkpoint selection: best validation accuracy. The internal test split will be evaluated only after training and model selection.

## Results

To be completed after training. Do not copy results from Experiments 001 or 002 into this record.

## Artifacts

- Notebook: [`notebooks/03_model_training.ipynb`](../../../notebooks/03_model_training.ipynb).
- History: `outputs/metrics/asl-alphabet/experiment-003_history.csv` (local, gitignored).
- Summary: `outputs/metrics/asl-alphabet/experiment-003_summary.json` (local, gitignored).
- Checkpoint: `models/asl-alphabet/experiment-003.keras` (local, gitignored).
