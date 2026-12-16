# Experiment 001 — one-epoch CNN baseline

**Purpose:** establish a first reference run for the A–Z image classifier and confirm that the training pipeline completes. This is an early baseline, not a final model result. The notebook output did not record the run date or hardware.

## Data and input

- Dataset: A–Z classes from the raw `Train` folder, using the local `../../../data/processed/splits.csv` manifest.
- Training: 107,647 images; validation: 23,059 images.
- Internal test: 23,082 images; not used in this experiment.
- Input: RGB images resized to 128 × 128 and normalized to float32 `[0, 1]` by the TensorFlow input pipeline.
- Label mapping: A=0 through Z=25.

## Model and training settings

- Framework: TensorFlow 2.22.0 with Keras.
- Architecture: 128 × 128 × 3 input; training-only random rotation (0.05), translation (0.05), and zoom (0.10); three convolution blocks with 32, 64, and 128 filters. Each block uses a 3 × 3 same-padded convolution, batch normalization, ReLU, and max pooling. The head uses global average pooling, dropout (0.30), a 128-unit ReLU dense layer, dropout (0.30), and a 26-unit softmax output.
- Parameters: 113,786 total (113,338 trainable; 448 non-trainable).
- Optimizer: Adam, learning rate 0.001.
- Loss and metric: sparse categorical cross-entropy and accuracy.
- Batch size: 64; epochs: 1; random seed: 42.
- Class weights: inverse-frequency weights calculated from the training split.
- Checkpoint selection: highest validation accuracy; saved locally at `../../../models/asl_baseline.keras` (gitignored).
- Runtime recorded by the notebook: 1,032 seconds for the epoch.

## Results

| Epoch | Training loss | Training accuracy | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0.8416 | 70.67% | 2.5044 | 52.20% |

![Experiment 001 training and validation loss and accuracy](training-curves.png)

## Interpretation

Training accuracy is about 18.5 percentage points above validation accuracy, and validation loss is substantially higher than training loss. Because this run has only one epoch, the graph shows single points rather than trends. This is an initial signal that generalization needs improvement, but it is too early to draw a final conclusion. The internal test split remains untouched and must not be used to tune this model.

## Reproduction and artifacts

- Notebook workflow: [`notebooks/03_model_training.ipynb`](../../../notebooks/03_model_training.ipynb). To reproduce this first run, set `EPOCHS = 1` and use the `baseline` checkpoint, history, and summary filenames recorded below; the current notebook may be configured for a later run.
- Recorded history and run summary: `../../../outputs/metrics/baseline_history.csv` and `../../../outputs/metrics/baseline_summary.json` (local, gitignored artifacts).
- Saved checkpoint: `../../../models/asl_baseline.keras` (local, gitignored artifact).
- For the next experiment, keep the data split fixed and record any changes to architecture, optimizer, learning rate, batch size, epochs, augmentation, or class weighting alongside the new train/validation metrics.
