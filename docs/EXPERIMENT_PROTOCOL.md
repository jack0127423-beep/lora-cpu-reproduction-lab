# Experiment protocol

## Question

How much of full fine-tuning performance can a low-rank update recover on a controlled domain shift, and what is the cost in trainable parameters and checkpoint bytes?

## Controlled setup

- Source task: standard MNIST classification.
- Target task: the same images and labels rotated by exactly 30 degrees.
- Model: 784 → 128 → 64 → 10 MLP with GELU activations.
- Base training: first 12,000 training examples, three epochs.
- Adaptation: first 5,000 rotated training examples, three epochs.
- Evaluation: first 3,000 rotated test examples.
- Seed: 42.
- Optimizer: AdamW, weight decay 1e-4.
- LoRA targets: `fc1` and `fc2`; the classifier remains frozen.
- Ranks: 1, 2, 4, 8, 16; `alpha = rank`.

The deterministic subset order is intentional: it keeps runtime low and makes exact reruns easy. It is not intended to maximize MNIST accuracy.

## Baselines

- `head_only`: freeze both hidden layers and adapt the classifier.
- `full_finetune`: train every parameter.
- `lora_rN`: freeze all original weights and train only rank-N adapters on both hidden layers.

## Acceptance criteria

- LoRA insertion changes the initial network output by no more than the test tolerance.
- Merged and unmerged inference differ by at most `1e-5`.
- Every LoRA configuration trains fewer parameters than full fine-tuning.
- On the recorded full protocol, the best LoRA result reaches at least 83% accuracy using no more than 15% trainable parameters.

## Limitations

- An MLP on MNIST is a mechanism-level demonstration, not a language-model benchmark.
- One seed is used for the canonical deterministic artifact. Multi-seed uncertainty is a useful future extension.
- CPU wall time varies and is not a hardware-independent performance metric.
