from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    metrics_path = Path(__file__).resolve().parent / "results" / "metrics.json"
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    methods = {item["method"]: item for item in payload["methods"]}
    required = {"head_only", "full_finetune"}
    if not required.issubset(methods) or not any(name.startswith("lora_r") for name in methods):
        raise AssertionError("missing required baseline or LoRA results")

    full = methods["full_finetune"]
    lora_results = [item for name, item in methods.items() if name.startswith("lora_r")]
    for result in lora_results:
        if result["trainable_parameters"] >= full["trainable_parameters"]:
            raise AssertionError(f"{result['method']} is not parameter efficient")
        if result["merge_max_abs_error"] > 1e-5:
            raise AssertionError(f"{result['method']} merge error exceeds tolerance")

    if payload["mode"] == "full":
        best = methods[payload["best_lora"]]
        if best["accuracy"] < 0.83:
            raise AssertionError("best LoRA accuracy is below the documented 83% acceptance threshold")
        if best["trainable_percent"] > 15:
            raise AssertionError("best LoRA uses more than 15% trainable parameters")
    print(f"verified {len(lora_results)} LoRA ranks in {payload['mode']} mode")


if __name__ == "__main__":
    main()
