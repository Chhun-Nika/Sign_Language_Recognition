# Experiment 005 — ImageNet-pretrained ResNet50

**Status:** configured; training has not started.

## Objective

Compare a pretrained ResNet50 transfer-learning model with the custom CNN using the same deduplicated A–Z split.

## Planned setup

- Data: `data/processed/splits.csv`, generated after exact deduplication and square-image filtering; 1,000 images per letter, split 700 / 150 / 150 per class.
- Input: RGB, 224 × 224, with `tf.keras.applications.resnet50.preprocess_input` applied to 0–255 values.
- Backbone: ResNet50 with ImageNet weights; frozen for this first run.
- Classifier head: global average pooling, dropout 0.30, 26-unit softmax.
- Optimizer: Adam, learning rate 0.001; sparse categorical cross-entropy; accuracy metric.
- Batch size: 16; epoch cap: 15; early stopping patience: 4; seed: 42.
- Checkpoint selection: best validation accuracy. Evaluate the internal test split only after training/model selection.

## Results

To be recorded after training.

## Artifacts

- Notebook: [`notebooks/pretrained_model/01_resnet50_transfer_learning.ipynb`](../../../notebooks/pretrained_model/01_resnet50_transfer_learning.ipynb).
- Checkpoint: `models/asl-alphabet/experiment-005-resnet50.keras` (local, gitignored).
- History and summary: `outputs/metrics/asl-alphabet/experiment-005-resnet50_*` (local, gitignored).
