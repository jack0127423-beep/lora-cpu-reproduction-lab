# LoRA From Scratch on CPU

[![CI](https://github.com/jack0127423-beep/lora-cpu-reproduction-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/jack0127423-beep/lora-cpu-reproduction-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/jack0127423-beep/lora-cpu-reproduction-lab/blob/main/notebooks/lora_rank_sweep.ipynb)

A deterministic, CPU-only reproduction lab for **LoRA (Low-Rank Adaptation)**. It independently implements the core update

`W' = W + (alpha / r) BA`

and measures the accuracy–parameter trade-off while adapting a classifier from standard MNIST to a fixed 30-degree rotated domain. No large model, GPU, paid API, or prebuilt LoRA library is required.

![Rank sweep](results/rank_sweep.png)

## Verified result

The committed metrics come from Windows 11, Python 3.12.13, PyTorch 2.13.0 CPU, seed 42.

| Method | Rank | Accuracy | Trainable parameters | Trainable share | Checkpoint |
|---|---:|---:|---:|---:|---:|
| Head only | — | 74.23% | 650 | 0.59% | 4.3 KiB |
| Full fine-tune | — | **89.13%** | 109,386 | 100% | 429.8 KiB |
| LoRA | 1 | 69.47% | 1,104 | 1.00% | 6.5 KiB |
| LoRA | 2 | 73.73% | 2,208 | 1.98% | 10.8 KiB |
| LoRA | 4 | 78.40% | 4,416 | 3.88% | 19.4 KiB |
| LoRA | 8 | 81.77% | 8,832 | 7.47% | 36.7 KiB |
| LoRA | 16 | **85.47%** | **17,664** | **13.90%** | **71.2 KiB** |

Rank 16 recovers most of full fine-tuning accuracy while training 6.2× fewer parameters and producing an 83% smaller task checkpoint. Rank 8 is the stronger compression point: 81.77% accuracy with 7.47% trainable parameters.

The maximum numerical difference before and after merging any trained adapter into its frozen base weight was `3.82e-6`.

![Predictions](results/predictions.png)

## Run it

```bash
git clone https://github.com/jack0127423-beep/lora-cpu-reproduction-lab.git
cd lora-cpu-reproduction-lab
python -m pip install -r requirements.txt
python run_experiment.py
python verify_results.py
```

Windows users can use `run.cmd`. The first run downloads MNIST into `data/`; the dataset is not committed.

For a smaller end-to-end smoke run:

```bash
python run_experiment.py --quick
```

The full recorded run uses 12,000 pretraining examples, 5,000 adaptation examples, 3,000 test examples, three epochs per stage, and ranks 1/2/4/8/16. It completed in under 25 seconds on the verification machine after dependencies and data were available. Runtime varies by CPU.

## What is tested

```bash
python -m unittest discover -s tests -v
```

The tests verify that:

- inserting zero-initialized LoRA adapters preserves the original output;
- only `A` and `B` adapter matrices are trainable;
- merging the low-rank update preserves inference output within tolerance;
- invalid ranks are rejected;
- the end-to-end result contains both baselines and a parameter-efficient LoRA result.

GitHub Actions runs unit tests on Python 3.10 and 3.12, plus a quick end-to-end reproduction on Python 3.12.

## Repository map

```text
lora_lab/layers.py       independent LoRALinear implementation
lora_lab/model.py        classifier, injection, merge helpers
lora_lab/training.py     deterministic training and evaluation
run_experiment.py        pretraining, baselines, rank sweep, plots
verify_results.py        machine-readable acceptance checks
tests/                   numerical and parameter-freezing tests
results/                 metrics, log, charts, social preview
notebooks/               one-click Colab entry point
docs/                    experiment protocol and technical note
```

## Scope and attribution

This is an educational small-scale reproduction of the **mechanism and parameter-efficiency trade-off**, not a claim to reproduce the paper's GPT-3 or GLUE benchmark numbers. The code was written independently and does not import or copy Microsoft's `loralib` implementation.

Method reference:

> Hu et al., “LoRA: Low-Rank Adaptation of Large Language Models,” ICLR 2022.
> [Paper](https://openreview.net/forum?id=nZeVKeeFYf9) · [Microsoft reference repository](https://github.com/microsoft/LoRA)

This repository is released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.

## 中文说明

本项目在 CPU 上独立实现 LoRA，并通过“标准 MNIST → 固定旋转 30° MNIST”的域迁移实验比较全参数微调、仅分类头微调和 LoRA 的多个秩。

核心结果是：rank 16 使用 13.90% 的可训练参数获得 85.47% 准确率；全参数微调为 89.13%。项目提供固定随机种子、真实指标 JSON、自动验收、GitHub Actions、Colab、结果图和权重合并误差检查，因此其他人可以直接复跑和核对，而不只是阅读一份演示代码。

如果你的结果与表格不一致，请提交 Issue，并附上平台、Python/PyTorch版本、命令、随机种子和完整输出。
