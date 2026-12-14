# TensorFlow data pipeline

`dataset.py` reads the generated split manifest and creates lazy, batched `tf.data.Dataset` objects. `transforms.py` decodes each image as RGB, resizes it to the configured dimensions, and converts its pixels from uint8 0–255 to float32 0–1 exactly once.

Each dataset yields `(images, labels)`, where image batches have shape `(batch, height, width, 3)` and labels are integer IDs from A=0 through Z=25. Training data is shuffled by default; validation and internal test data preserve manifest order.

## Create a dataset

Run `notebooks/02_preprocessing.ipynb` to create `data/processed/splits.csv`. From the project root, make the `src/` package importable in your shell with `export PYTHONPATH=src`, then run:

```python
from asl_recognition.data import make_dataset

train_ds = make_dataset(
    "data/processed/splits.csv",
    split="train",
    batch_size=32,
    image_size=(128, 128),
    seed=42,
)
validation_ds = make_dataset(
    "data/processed/splits.csv",
    split="validation",
    batch_size=32,
)
internal_test_ds = make_dataset(
    "data/processed/splits.csv",
    split="internal_test",
    batch_size=32,
)
```

The provided Kaggle `Test` folder is separate from this manifest and is not used by these datasets.
