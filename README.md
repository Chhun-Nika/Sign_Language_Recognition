# ASL Alphabet Recognition

This project explores CNN-based classification of isolated ASL alphabet images (A–Z). See [`../docs/project-proposal.md`](../docs/project-proposal.md) for the project scope and planned approach.

## Project layout

- `configs/` - shared configuration such as image size and training settings.
- `data/` - dataset guidance and local raw/processed data.
- `notebooks/` - exploratory and experimental notebooks.
- `experiments/` - an index with a separate folder and record for each model run.
- `models/` - saved model checkpoints; large generated files stay out of source control.
- `src/asl_recognition/` - reusable data, model, training, evaluation, and prediction code.
- `outputs/` - generated metrics and figures.

## Data workflow

Install the project dependencies in the active environment:

```bash
pip install -r requirements.txt
```

Run the numbered notebooks in `notebooks/` order. `01_eda.ipynb` reviews the raw dataset; `02_preprocessing.ipynb` writes the local `data/processed/splits.csv` manifest. The TensorFlow loader in `src/asl_recognition/data/` reads that manifest and lazily decodes, resizes, and normalizes images for training. See [`data/README.md`](data/README.md) for the dataset decision and [`src/asl_recognition/data/README.md`](src/asl_recognition/data/README.md) for loader usage.

## Apple silicon GPU setup

On an M-series Mac, use a separate Python 3.12 environment with TensorFlow Metal. The existing `.venv` can still be used for other work. If `uv` is installed, create the GPU environment from the project directory with:

```bash
uv python install 3.12
uv venv --python 3.12 .venv-gpu
uv pip install --python .venv-gpu/bin/python -r requirements-gpu-macos.txt
```

Register the environment as a Jupyter kernel:

```bash
.venv-gpu/bin/python -m ipykernel install --user --name asl-gpu --display-name "ASL GPU (Python 3.12)"
```

Open `notebooks/03_model_training.ipynb` in VS Code and choose **Select Kernel → Jupyter Kernels → ASL GPU (Python 3.12)**. If it is not listed immediately, reload the VS Code window. After running the notebook's import cell, check GPU detection in a cell:

```python
print(tf.config.list_physical_devices("GPU"))
```

The output should include `PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')`. TensorFlow uses the detected GPU automatically for supported operations; the image loader and some operations may still run on the CPU. If the list is empty, confirm that the notebook is using `.venv-gpu/bin/python`, then restart the kernel.

For command-line training on the Mac, run:

```bash
PYTHONPATH=src .venv-gpu/bin/python -m asl_recognition.train --epochs 5 --batch-size 64
```

## Train the CNN baseline

After running `02_preprocessing.ipynb` successfully, activate the virtual environment and train the baseline from Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = "src"
python -m asl_recognition.train --epochs 20 --batch-size 64
```

The workflow uses only the `train` and `validation` splits. It saves the validation-selected checkpoint to `models/asl_baseline.keras`, the epoch history to `outputs/metrics/baseline_history.csv`, and the run summary to `outputs/metrics/baseline_summary.json`. The `internal_test` split is reserved for final evaluation and is not used during training.
