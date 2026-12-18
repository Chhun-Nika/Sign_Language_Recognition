# Notebooks

Run the project notebooks in numbered order so each stage builds on the previous one:

1. `01_eda.ipynb` explores the raw dataset and records the findings.
2. `02_preprocessing.ipynb` creates the reproducible data split manifest. TensorFlow handles image loading and transformations during model training.
3. `03_model_training.ipynb` trains the baseline using the prepared split manifest. Record each run's settings and train/validation results in [`experiments/README.md`](../experiments/README.md); use the separate internal test split only for final evaluation.

4. `04_model_evaluation.ipynb` evaluates the validation-selected model on `internal_test` and displays overall metrics, per-letter precision/recall/F1, and a confusion matrix. It defaults to the ResNet50 checkpoint trained by `pretrained_model/01_resnet50_transfer_learning.ipynb`; that checkpoint must exist locally before running evaluation.

The preprocessing notebook writes a manifest rather than making copies of the raw image files. Keep raw data unchanged.
