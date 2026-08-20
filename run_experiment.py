from __future__ import annotations

import argparse
import copy
import io
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import functional as TF

from lora_lab.model import (
    DigitMLP,
    inject_lora,
    merge_lora_weights,
    total_parameter_count,
    trainable_parameter_count,
)
from lora_lab.training import evaluate, seed_everything, train_epochs


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


class FixedRotation:
    def __init__(self, angle: float) -> None:
        self.angle = angle

    def __call__(self, image):
        return TF.rotate(image, self.angle)


@dataclass
class MethodResult:
    method: str
    rank: int | None
    accuracy: float
    loss: float
    trainable_parameters: int
    trainable_percent: float
    checkpoint_kib: float
    training_seconds: float
    merge_max_abs_error: float | None
    losses: list[float]


def loader(dataset, count: int, batch_size: int, shuffle: bool, seed: int) -> DataLoader:
    subset = Subset(dataset, range(min(count, len(dataset))))
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        subset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        generator=generator,
    )


def serialized_size_kib(model: nn.Module, trainable_only: bool) -> float:
    state = {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if not trainable_only or any(
            name == parameter_name
            for parameter_name, parameter in model.named_parameters()
            if parameter.requires_grad
        )
    }
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return len(buffer.getvalue()) / 1024


def make_model(base_state: dict[str, torch.Tensor], width: int) -> DigitMLP:
    model = DigitMLP(width=width)
    model.load_state_dict(copy.deepcopy(base_state))
    return model


def train_method(
    method: str,
    base_state: dict[str, torch.Tensor],
    width: int,
    rank: int | None,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    device: torch.device,
    seed: int,
) -> tuple[MethodResult, nn.Module]:
    seed_everything(seed)
    model = make_model(base_state, width)
    trainable_only_checkpoint = True
    if method == "full_finetune":
        learning_rate = 5e-4
        trainable_only_checkpoint = False
    elif method == "head_only":
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.classifier.parameters():
            parameter.requires_grad = True
        learning_rate = 1e-3
    elif method == "lora":
        assert rank is not None
        inject_lora(model, rank=rank, alpha=rank)
        learning_rate = 1e-3
    else:
        raise ValueError(f"unknown method: {method}")

    started = time.perf_counter()
    losses = train_epochs(model, train_loader, epochs, learning_rate, device)
    elapsed = time.perf_counter() - started
    score = evaluate(model, test_loader, device)
    merge_error = None
    if method == "lora":
        images, _ = next(iter(test_loader))
        images = images.to(device)
        model.eval()
        with torch.inference_mode():
            before = model(images)
            merge_lora_weights(model)
            after = model(images)
        merge_error = float((before - after).abs().max())

    trainable = trainable_parameter_count(model)
    total = total_parameter_count(model)
    result = MethodResult(
        method=method if rank is None else f"lora_r{rank}",
        rank=rank,
        accuracy=score.accuracy,
        loss=score.loss,
        trainable_parameters=trainable,
        trainable_percent=100 * trainable / total,
        checkpoint_kib=serialized_size_kib(model, trainable_only_checkpoint),
        training_seconds=elapsed,
        merge_max_abs_error=merge_error,
        losses=losses,
    )
    return result, model


def get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = ["arialbd.ttf" if bold else "arial.ttf", "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def plot_summary(results: list[MethodResult], output: Path) -> None:
    canvas = Image.new("RGB", (1280, 640), "#f8fafc")
    draw = ImageDraw.Draw(canvas)
    draw.text((55, 28), "LoRA on CPU: accuracy vs. trainable parameters", fill="#0f172a", font=get_font(34, True))
    labels = [item.method.replace("_", " ") for item in results]
    bar_width = 62
    gap = 19
    chart_top, chart_bottom = 125, 525
    for chart_index, (title, values, formatter) in enumerate(
        [
            ("Rotated-MNIST accuracy", [100 * item.accuracy for item in results], lambda value: f"{value:.1f}%"),
            ("Trainable parameters", [item.trainable_parameters for item in results], lambda value: f"{int(value):,}"),
        ]
    ):
        left = 55 + chart_index * 620
        draw.text((left, 82), title, fill="#334155", font=get_font(22, True))
        maximum = max(values) or 1
        for index, (item, label, value) in enumerate(zip(results, labels, values)):
            x0 = left + index * (bar_width + gap)
            height = max(2, int((value / maximum) * (chart_bottom - chart_top)))
            y0 = chart_bottom - height
            color = "#7c3aed" if item.rank is not None else "#64748b"
            draw.rounded_rectangle((x0, y0, x0 + bar_width, chart_bottom), radius=6, fill=color)
            draw.text((x0, y0 - 25), formatter(value), fill="#0f172a", font=get_font(13), anchor="la")
            short_label = label.replace("finetune", "full").replace("head only", "head")
            draw.text((x0 + bar_width // 2, chart_bottom + 14), short_label, fill="#475569", font=get_font(13), anchor="ma")
    draw.text((55, 595), "Gray = baselines   Purple = LoRA rank sweep", fill="#64748b", font=get_font(17))
    canvas.save(output)


def plot_predictions(model: nn.Module, test_loader: DataLoader, device: torch.device, output: Path) -> None:
    images, labels = next(iter(test_loader))
    with torch.inference_mode():
        predictions = model(images.to(device)).argmax(dim=1).cpu()
    canvas = Image.new("RGB", (900, 420), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((450, 24), "Best LoRA adapter on 30-degree rotated MNIST", fill="#0f172a", font=get_font(25, True), anchor="ma")
    for index in range(10):
        row, column = divmod(index, 5)
        x, y = 35 + column * 172, 70 + row * 170
        normalized = images[index, 0] * 0.3081 + 0.1307
        tile = TF.to_pil_image(normalized.clamp(0, 1)).resize((112, 112))
        canvas.paste(tile.convert("RGB"), (x + 25, y))
        correct = predictions[index] == labels[index]
        caption = f"pred {predictions[index].item()} / true {labels[index].item()}"
        draw.text((x + 81, y + 122), caption, fill="#15803d" if correct else "#dc2626", font=get_font(15), anchor="ma")
    canvas.save(output)


def plot_social_preview(best: MethodResult, output: Path) -> None:
    canvas = Image.new("RGB", (1280, 640), "#0f172a")
    draw = ImageDraw.Draw(canvas)
    draw.text((85, 105), "LoRA From Scratch", fill="white", font=get_font(58, True))
    draw.text((85, 185), "A deterministic CPU reproduction lab", fill="#c4b5fd", font=get_font(29))
    draw.text((85, 315), f"{best.trainable_percent:.2f}%", fill="#a78bfa", font=get_font(62, True))
    draw.text((85, 390), "trainable parameters", fill="white", font=get_font(23))
    draw.text((700, 315), f"{best.accuracy * 100:.1f}%", fill="#34d399", font=get_font(62, True))
    draw.text((700, 390), "rotated-MNIST accuracy", fill="white", font=get_font(23))
    draw.text((85, 540), "rank sweep  |  merge verification  |  GitHub Actions  |  one command", fill="#94a3b8", font=get_font(21))
    canvas.save(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the deterministic LoRA CPU reproduction.")
    parser.add_argument("--quick", action="store_true", help="Use a small subset for a fast smoke run.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = {
        "width": 96 if args.quick else 128,
        "pretrain_samples": 3000 if args.quick else 12000,
        "adapt_samples": 1500 if args.quick else 5000,
        "test_samples": 1000 if args.quick else 3000,
        "pretrain_epochs": 1 if args.quick else 3,
        "adapt_epochs": 1 if args.quick else 3,
        "batch_size": 128,
        "ranks": [1, 4] if args.quick else [1, 2, 4, 8, 16],
        "rotation_degrees": 30,
        "seed": args.seed,
    }
    seed_everything(args.seed)
    device = torch.device("cpu")
    standard_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
    shifted_transform = transforms.Compose(
        [FixedRotation(config["rotation_degrees"]), transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    standard_train = datasets.MNIST(args.data_dir, train=True, download=True, transform=standard_transform)
    shifted_train = datasets.MNIST(args.data_dir, train=True, download=True, transform=shifted_transform)
    shifted_test = datasets.MNIST(args.data_dir, train=False, download=True, transform=shifted_transform)

    pretrain_loader = loader(standard_train, config["pretrain_samples"], config["batch_size"], True, args.seed)
    adapt_loader = loader(shifted_train, config["adapt_samples"], config["batch_size"], True, args.seed + 1)
    test_loader = loader(shifted_test, config["test_samples"], config["batch_size"], False, args.seed + 2)

    base = DigitMLP(width=config["width"])
    started = time.perf_counter()
    pretrain_losses = train_epochs(base, pretrain_loader, config["pretrain_epochs"], 1e-3, device)
    pretraining_seconds = time.perf_counter() - started
    before_adaptation = evaluate(base, test_loader, device)
    base_state = copy.deepcopy(base.state_dict())

    results: list[MethodResult] = []
    trained_models: dict[str, nn.Module] = {}
    for method, rank in [("head_only", None), ("full_finetune", None)]:
        result, model = train_method(method, base_state, config["width"], rank, adapt_loader, test_loader, config["adapt_epochs"], device, args.seed)
        results.append(result)
        trained_models[result.method] = model
        print(f"{result.method:14s} accuracy={result.accuracy:.4f} trainable={result.trainable_parameters:,}")
    for rank in config["ranks"]:
        result, model = train_method("lora", base_state, config["width"], rank, adapt_loader, test_loader, config["adapt_epochs"], device, args.seed)
        results.append(result)
        trained_models[result.method] = model
        print(f"{result.method:14s} accuracy={result.accuracy:.4f} trainable={result.trainable_parameters:,}")

    best_lora = max((item for item in results if item.rank is not None), key=lambda item: item.accuracy)
    RESULTS.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": "LoRA adaptation from standard to 30-degree rotated MNIST",
        "mode": "quick" if args.quick else "full",
        "config": config,
        "environment": {
            "python": sys.version.split()[0],
            "pytorch": torch.__version__,
            "torchvision": torchvision.__version__,
            "platform": platform.platform(),
            "device": str(device),
        },
        "base": {
            "rotated_accuracy_before_adaptation": before_adaptation.accuracy,
            "pretraining_seconds": pretraining_seconds,
            "pretraining_losses": pretrain_losses,
        },
        "methods": [asdict(item) for item in results],
        "best_lora": best_lora.method,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    plot_summary(results, RESULTS / "rank_sweep.png")
    plot_predictions(trained_models[best_lora.method], test_loader, device, RESULTS / "predictions.png")
    plot_social_preview(best_lora, RESULTS / "social-preview.png")
    print(f"results written to {RESULTS}")


if __name__ == "__main__":
    main()
