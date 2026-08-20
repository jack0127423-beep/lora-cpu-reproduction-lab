# v1.0.0 — Verified CPU reproduction

This first release provides an independent, deterministic implementation of LoRA and a complete rank-sweep experiment on a 30-degree rotated-MNIST domain shift.

## Verified results

- Full fine-tuning: 89.13% accuracy, 109,386 trainable parameters.
- LoRA rank 16: 85.47% accuracy, 17,664 trainable parameters (13.90%).
- LoRA rank 8: 81.77% accuracy, 8,832 trainable parameters (7.47%).
- Maximum adapter merge error across all ranks: below 4e-6.
- Full experiment completed on CPU in under 25 seconds on the maintainer's machine, excluding dependency installation and dataset download.

The release includes source, deterministic tests, recorded metrics, result figures, a Colab notebook, and a GitHub Actions workflow.
