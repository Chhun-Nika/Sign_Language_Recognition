# Five-class experiment (A–E)

Use `01_five_class_experiment.ipynb` to sample 700 square images from each A–E training folder, create a reproducible 70/15/15 split, train a five-output CNN, and evaluate its internal test split. The source test folder and letters F–Z plus `del`, `nothing`, and `space` are excluded.

The notebook writes a separate manifest to `data/processed/five_class_splits.csv`, checkpoint to `models/five-class/experiment-001.keras`, and metrics under `outputs/metrics/five-class/`. It does not overwrite the 26-class experiment files.
