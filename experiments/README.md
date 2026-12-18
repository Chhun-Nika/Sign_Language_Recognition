# Experiment index

Experiments are grouped by dataset source. Numbering starts at 001 within each dataset group. Each run has a README recording its setup, results, and interpretation.

## kapillondhe/american-sign-language

- [Experiment 001](kapillondhe-asl/experiment-001/README.md) — one-epoch CNN baseline; validation accuracy 52.20%.
- [Experiment 002](kapillondhe-asl/experiment-002/README.md) — five-epoch CNN; validation accuracy 99.16%, internal test accuracy 99.20%.

## ASL Alphabet Dataset

- [Experiment 001](asl-alphabet/experiment-001/README.md) — balanced 500-images-per-letter CNN baseline; best validation accuracy 12.41% at epoch 5. Full internal test evaluation is pending.
- [Experiment 002](asl-alphabet/experiment-002/README.md) — 20-epoch cap with early stopping; stopped at epoch 10, best validation accuracy 16.97% at epoch 6. Internal test evaluation not performed.

- [Experiment 003](asl-alphabet/experiment-003/README.md) — CNN hyperparameter study using 1,000 square images per letter; Run 01 best validation accuracy 57.51% at epoch 12, internal test pending.

- [Experiment 004](asl-alphabet/experiment-004/README.md) — CNN with all augmentation disabled; configured, training pending.

- [Experiment 005](asl-alphabet/experiment-005/README.md) — ImageNet-pretrained ResNet50 transfer learning; configured, training pending.
