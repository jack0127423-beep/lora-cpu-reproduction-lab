from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from .layers import LoRALinear


class DigitMLP(nn.Module):
    """Compact MNIST classifier with named linear layers for adapter injection."""

    def __init__(self, width: int = 128) -> None:
        super().__init__()
        self.width = width
        self.fc1 = nn.Linear(28 * 28, width)
        self.fc2 = nn.Linear(width, width // 2)
        self.classifier = nn.Linear(width // 2, 10)
        self.activation = nn.GELU()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = images.flatten(1)
        x = self.activation(self.fc1(x))
        x = self.activation(self.fc2(x))
        return self.classifier(x)


def inject_lora(
    model: nn.Module,
    rank: int,
    target_names: Iterable[str] = ("fc1", "fc2"),
    alpha: float | None = None,
    dropout: float = 0.0,
) -> nn.Module:
    """Freeze a model and replace selected direct child linear layers with LoRA."""

    targets = set(target_names)
    for parameter in model.parameters():
        parameter.requires_grad = False

    missing = targets.difference(dict(model.named_children()))
    if missing:
        raise KeyError(f"unknown target layers: {sorted(missing)}")

    for name, child in list(model.named_children()):
        if name in targets:
            if not isinstance(child, nn.Linear):
                raise TypeError(f"target {name!r} is not nn.Linear")
            setattr(model, name, LoRALinear(child, rank, alpha, dropout))
    return model


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def total_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def merge_lora_weights(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()


def unmerge_lora_weights(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()
