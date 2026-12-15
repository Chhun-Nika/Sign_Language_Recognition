# Notebooks

Run the project notebooks in numbered order so each stage builds on the previous one:

1. `01_eda.ipynb` explores the raw dataset and records the findings.
2. `02_preprocessing.ipynb` creates the reproducible data split manifest. TensorFlow handles image loading and transformations during model training.
3. `03_model_training.ipynb` trains the baseline using the prepared split manifest. Record each run's settings and train/validation results in [`experiments/README.md`](../experiments/README.md); use the separate internal test split only for final evaluation.

The preprocessing notebook writes a manifest rather than making copies of the raw image files. Keep raw data unchanged.
