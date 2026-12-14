# Dataset notes

## Source and layout

The raw data comes from the Kaggle dataset [`kapillondhe/american-sign-language`](https://www.kaggle.com/datasets/kapillondhe/american-sign-language). It has `Train/` and `Test/` folders, each containing 28 class folders: A–Z, `Nothing`, and `Space`. The project currently includes A–Z only; `Nothing` and `Space` are excluded. No `Delete` class is present in the downloaded archive.

All 165,782 image files were readable JPEGs at 400 × 400 pixels in RGB mode. The A–Z counts are 153,788 images in raw `Train` and 104 images in the provided `Test` folder (four per letter). Training class counts range from 4,542 (U) to 5,996.

## Split decision

The provided A–Z `Test` folder is only 0.0676% of the A–Z images, so it is kept separate and is not used as the project's main evaluation set. The project creates a reproducible, stratified 70% train / 15% validation / 15% internal test split from the A–Z images in raw `Train`, using seed 42. The generated manifest is `processed/splits.csv` and records each relative path, letter, label ID, and split.

The EDA's SHA-256 check found no byte-for-byte duplicates within raw A–Z `Train` or between raw A–Z `Train` and `Test`. Visually similar images with different file contents were not checked. Raw files remain unchanged.

## Recreate the manifest and TensorFlow datasets

1. Place the downloaded archive under `data/raw/ASL_Dataset/` without changing its contents.
2. Run `notebooks/01_eda.ipynb` to review the source data.
3. Run `notebooks/02_preprocessing.ipynb` to recreate `processed/splits.csv`.
4. Use `make_dataset` from `asl_recognition.data.dataset` to load a split for model training or evaluation. TensorFlow decodes and resizes images to 128 × 128 RGB and scales pixels to 0–1 once.

Raw data and generated processed files are excluded from version control. Each teammate should generate the manifest locally by running the numbered notebooks in order.
