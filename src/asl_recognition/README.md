# ASL recognition package

This package contains the reusable project implementation. Keep modules focused: data loading and transforms under `data/`, with model, training, evaluation, prediction, and future app entry points at the package level.

## Baseline training

The baseline uses TensorFlow/Keras and a three-block CNN (32, 64, and 128 filters), Batch Normalization, max pooling, global average pooling, dropout, and a 26-way softmax output. The data loader converts images to RGB, resizes them to 128 × 128, and normalizes pixels to `[0, 1]`. Training-only augmentation applies small rotations, translations, and zooms; horizontal flipping is excluded because orientation may matter for ASL signs.

From the project root, run:

```bash
PYTHONPATH=src python -m asl_recognition.train
```

On Windows PowerShell, use `$env:PYTHONPATH = "src"` before the command. The workflow loads only `train` and `validation`, uses inverse-frequency class weights, and selects the checkpoint with the highest validation accuracy. It never loads `internal_test`.

Default artifacts are `models/asl_baseline.keras`, `outputs/metrics/baseline_history.csv`, and `outputs/metrics/baseline_summary.json`.

## Final evaluation

`evaluate.py` evaluates a selected checkpoint on `internal_test` only. It saves loss, accuracy, macro and weighted precision/recall/F1 metrics to JSON; per-class metrics to CSV; and a labelled confusion matrix to PNG.

```bash
PYTHONPATH=src python -m asl_recognition.evaluate \
  --checkpoint models/asl-alphabet/experiment-005-resnet50.keras \
  --model-kind resnet50 --batch-size 16
```

Use `--model-kind baseline` for the custom 128 × 128 CNN, or `auto` to infer the kind from the checkpoint input shape. Run this only after validation-based model selection.
