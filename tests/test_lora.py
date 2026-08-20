import copy
import unittest

import torch
from torch import nn

from lora_lab.layers import LoRALinear
from lora_lab.model import DigitMLP, inject_lora, merge_lora_weights, trainable_parameter_count


class TestLoRA(unittest.TestCase):
    def test_injection_preserves_initial_output(self) -> None:
        torch.manual_seed(7)
        base = DigitMLP(width=32)
        adapted = copy.deepcopy(base)
        images = torch.randn(4, 1, 28, 28)
        expected = base(images)
        inject_lora(adapted, rank=4)
        torch.testing.assert_close(adapted(images), expected)

    def test_only_adapter_parameters_are_trainable(self) -> None:
        model = inject_lora(DigitMLP(width=32), rank=2)
        trainable_names = {name for name, value in model.named_parameters() if value.requires_grad}
        self.assertEqual(trainable_names, {"fc1.lora_a", "fc1.lora_b", "fc2.lora_a", "fc2.lora_b"})
        self.assertEqual(trainable_parameter_count(model), 2 * (784 + 32) + 2 * (32 + 16))

    def test_merge_preserves_output(self) -> None:
        torch.manual_seed(11)
        model = inject_lora(DigitMLP(width=32), rank=4)
        with torch.no_grad():
            model.fc1.lora_b.normal_()
            model.fc2.lora_b.normal_()
        images = torch.randn(3, 1, 28, 28)
        before = model(images)
        merge_lora_weights(model)
        after = model(images)
        torch.testing.assert_close(after, before, rtol=1e-5, atol=1e-5)

    def test_invalid_rank_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            LoRALinear(nn.Linear(3, 2), rank=0)


if __name__ == "__main__":
    unittest.main()
