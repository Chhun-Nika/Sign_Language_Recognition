# Experiment 002 — five-epoch CNN baseline

**Purpose:** continue the baseline run for five epochs and measure performance on the held-out internal test split. This experiment uses the original Kaggle dataset and the existing split manifest; it is the reference point for later dataset changes.

## Data and input

- Dataset: A–Z images from the Kaggle `Train` folder, using `data/processed/splits.csv`.
- Training: 107,647 images; validation: 23,059 images; internal test: 23,082 images.
- The internal test split was not used during training or checkpoint selection. It was evaluated once after training.
- Input: RGB images resized to 128 × 128 and normalized to float32 `[0, 1]` by the TensorFlow input pipeline.
- Labels: A=0 through Z=25.

## Model and training settings

- Framework: TensorFlow 2.16.2 with Keras 3.3.3 and TensorFlow Metal on Apple M3.
- Architecture: three convolution blocks with 32, 64, and 128 filters; each uses a 3 × 3 same-padded convolution, batch normalization, ReLU, and max pooling. The classifier uses global average pooling, dropout (0.30), a 128-unit ReLU dense layer, dropout (0.30), and a 26-class softmax output.
- Training augmentation: random rotation (0.05), translation (0.05), and zoom (0.10); no horizontal flip.
- Optimizer: Adam, learning rate 0.001. Loss: sparse categorical cross-entropy. Class weights: inverse-frequency weights based on the training split.
- Batch size: 64; requested epochs: 5; seed: 42. All five epochs completed.
- Checkpoint selection: highest validation accuracy; the selected checkpoint is the Experiment 002 checkpoint (local, gitignored).

## Results

| Measure | Result |
|---|---:|
| Best validation accuracy | 99.16% (epoch 5) |
| Best validation loss | 0.0272 (epoch 5) |
| Internal test accuracy | 99.20% (23,082 images) |
| Internal test loss | 0.0281 |

The full internal test evaluation used the same `make_dataset` preprocessing pipeline as training and validation. Two-image notebook previews are examples only and are not the source of the test accuracy above.

## Interpretation and limits

The model performs very well on held-out images from this dataset, with validation and internal test scores close to each other. This does not guarantee performance on photos from different backgrounds, lighting, framing, or participants. A supplied raw `Test/A/image.png` example was predicted as C despite its known label A; this single external example is a useful failure case, not a reliable estimate of external accuracy. The dataset README records why the next work will investigate broader image diversity while preserving this experiment as the baseline.

## Reproduction and artifacts

- Notebook: [`notebooks/03_model_training.ipynb`](../../../notebooks/03_model_training.ipynb). At the time of this run it used `EPOCHS = 5`.
- The original checkpoint and CSV history were local and were overwritten by the first run on the ASL Alphabet Dataset. The recorded settings and results in this README preserve the Experiment 002 record.
- Test accuracy was computed by evaluating this checkpoint against `split='internal_test'` from the manifest. The code helper in `src/asl_recognition/evaluate.py` is not yet implemented, so evaluation was run directly through the TensorFlow dataset/model API.
