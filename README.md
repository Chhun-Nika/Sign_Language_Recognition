# ASL Alphabet Recognition

This project explores CNN-based classification of isolated ASL alphabet images (A–Z). See [`../docs/project-proposal.md`](../docs/project-proposal.md) for the project scope and planned approach.

## Project layout

- `configs/` - shared configuration such as image size and training settings.
- `data/` - dataset guidance and local raw/processed data.
- `notebooks/` - exploratory and experimental notebooks.
- `models/` - saved model checkpoints; large generated files stay out of source control.
- `src/asl_recognition/` - reusable data, model, training, evaluation, and prediction code.
- `outputs/` - generated metrics and figures.

The package structure is an initial scaffold. Implementation choices and setup commands will be added as the framework and workflow are selected.
