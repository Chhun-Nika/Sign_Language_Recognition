# ASL Alphabet Recognition

This project explores CNN-based classification of isolated ASL alphabet images (A–Z). See [`../docs/project-proposal.md`](../docs/project-proposal.md) for the project scope and planned approach.

## Project layout

- `configs/` - shared configuration such as image size and training settings.
- `data/` - dataset guidance and local raw/processed data.
- `notebooks/` - exploratory and experimental notebooks.
- `models/` - saved model checkpoints; large generated files stay out of source control.
- `src/asl_recognition/` - reusable data, model, training, evaluation, and prediction code.
- `outputs/` - generated metrics and figures.

## Data workflow

Install the project dependencies in the active environment:

```bash
pip install -r requirements.txt
```

Run the numbered notebooks in `notebooks/` order. `01_eda.ipynb` reviews the raw dataset; `02_preprocessing.ipynb` writes the local `data/processed/splits.csv` manifest. The TensorFlow loader in `src/asl_recognition/data/` reads that manifest and lazily decodes, resizes, and normalizes images for training. See [`data/README.md`](data/README.md) for the dataset decision and [`src/asl_recognition/data/README.md`](src/asl_recognition/data/README.md) for loader usage.
