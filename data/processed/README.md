# Processed data

`splits.csv` is generated locally by running `notebooks/02_preprocessing.ipynb` after the dataset is placed in `data/raw/ASL_Dataset/`. It is intentionally gitignored because it is reproducible from the raw dataset and notebook.

The manifest contains `path`, `label`, `label_id`, and `split` columns. Its split values are `train`, `validation`, and `internal_test`; paths are relative to the project root. The fixed random seed is 42, and the target proportions are 70% / 15% / 15%, stratified by A–Z class.

The TensorFlow loader in `src/asl_recognition/data/dataset.py` reads this manifest to construct a split. Do not use the internal test split for training or model selection. The small provided Kaggle `Test` folder remains separate.
