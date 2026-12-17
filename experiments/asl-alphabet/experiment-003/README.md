# Experiment 003 — CNN hyperparameter study on square images

**Status:** Baseline retrain completed; rotation-only Run 03 is configured and pending.

## Objective

Study the CNN baseline on the updated square-image sample and compare hyperparameter settings within this experiment. Keep the baseline checkpoint separate and protected. Save each hyperparameter run to a distinct checkpoint so comparisons cannot overwrite the baseline. Store each run’s history and summary separately, and record its outcomes in the table below.

## Data held constant across runs

- Source: `data/raw/ASL_Alphabet_Dataset/asl_alphabet_train/` only.
- Exclude non-square images, exact duplicates, the source test directory, and `del`, `nothing`, and `space`.
- Randomly select 1,000 square images per letter with seed 42 (26,000 total).
- Split each class into 700 training, 150 validation, and 150 internal test images (18,200 / 3,900 / 3,900 overall).
- Input: RGB 128 × 128, float32 scaled to [0, 1].
- Before training, rerun `notebooks/02_preprocessing.ipynb` and confirm the manifest has the expected counts.

The EDA exact-hash scan found 78,838 duplicate groups (78,838 extra copies) among 206,137 A–Z source training files, including 23 duplicate groups with conflicting class labels. Preprocessing now samples unique square image contents and excludes cross-label conflicts before splitting.

## Run comparison

| Run | Learning rate | Augmentation | Batch size | Epoch cap | Early stopping patience | Best epoch | Best validation accuracy | Internal test accuracy | Status |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| 01 | 0.001 (recorded summary) | Rotation 0.05, translation 0.05, zoom 0.10 | 64 | 20 | 4 (stopped after 16 epochs) | 12 | 57.51% | Not evaluated | Complete |
| 02 | 0.0005 (recorded summary) | Rotation 0.05, translation 0.05, zoom 0.10 | 64 | 20 | 4 (stopped after 10 epochs) | 6 | 28.64% | Not evaluated | Complete |
| Baseline retrain | 0.001 | Rotation 0.05, translation 0.05, zoom 0.10 | 64 | 20 | 4 (stopped after 16 epochs) | 12 | 57.51% | Not evaluated | Complete |
| 03 — rotation only | 0.001 | Rotation 0.05; translation 0; zoom 0 | 64 | 20 | 4 | 17 | 62.79% | Not evaluated | Complete |

Runs 01 and 02 used the 1,000-per-class manifest (700 / 150 / 150 per class), 128 × 128 input, and seed 42. Run 01 used learning rate 0.001 and completed 16 epochs; Run 02 used learning rate 0.0005 and completed 10 epochs. These are the settings recorded in their saved summaries. The internal test split has not been evaluated for these runs. Keep architecture, data selection, split, and seed fixed while comparing later runs unless the table explicitly records a change. Give each future run its own checkpoint path. Evaluate the internal test split only after selecting the model using validation results.

## Shared model and per-run artifacts

- Protected baseline checkpoint: `models/asl-alphabet/experiment-003-baseline.keras` (local, gitignored).
- Rotation-only Run 03 checkpoint: `models/asl-alphabet/experiment-003-run-03-rotation-only.keras` (local, gitignored). History and summary: `outputs/metrics/asl-alphabet/experiment-003_run-03-rotation-only_*` (local, gitignored).
- Run 01 history: `outputs/metrics/asl-alphabet/experiment-003_run-01_history.csv` (local, gitignored).
- Run 01 summary: `outputs/metrics/asl-alphabet/experiment-003_run-01_summary.json` (local, gitignored); it records the effective learning rate and completed epochs.
- Run 02 history and summary are stored in separate files with the `run-02` suffix. The shared checkpoint stores the epoch with the best validation accuracy across the runs that have saved to that path.
- Notebook: [`notebooks/03_model_training.ipynb`](../../../notebooks/03_model_training.ipynb).
