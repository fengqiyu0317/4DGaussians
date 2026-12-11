import unittest
from unittest.mock import patch

import torch
from torch import nn

from scene import fp16_heads


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class HeadPrecisionTest(unittest.TestCase):
    def check_inference(self):
        for channels in (1, 3, 4, 48, 64, 128):
            with self.subTest(channels=channels), torch.no_grad():
                layer = fp16_heads.FP16HeadLinear(64, channels).cuda()
                layer.weight.zero_()
                layer.weight[:, :3] = torch.tensor([1.0003, 2**-12, 256.], device="cuda")
                layer.bias.fill_(2**-20)
                x = torch.zeros(2, 64, device="cuda")
                x[0, :2] = torch.tensor([1.0003, 1.], device="cuda")
                x[1, 2] = 256.
                y = layer(x)
                # Row 0 detects FP32 operands, an FP16 accumulator/output or FP16 bias addition.
                # Row 1 exceeds the largest finite FP16 value.
                expected = torch.tensor([1 + 2**-12 + 2**-20, 65536.], device="cuda")
                self.assertEqual(y.dtype, torch.float32)
                torch.testing.assert_close(y, expected[:, None].expand_as(y), atol=0, rtol=0)
                self.assertEqual(layer(x[:0]).shape, (0, channels))

    def test_default_inference(self):
        self.check_inference()

    def test_legacy_cublas(self):
        with patch.object(fp16_heads, "_HAS_FP32_MM", False):
            self.check_inference()

    def test_training_and_checkpoint(self):
        ref = nn.Linear(64, 3).cuda()
        layer = fp16_heads.FP16HeadLinear(64, 3).cuda()
        layer.load_state_dict(ref.state_dict(), strict=True)
        x = torch.randn(13, 64, device="cuda", requires_grad=True)
        y = layer(x)
        targets = (x, layer.weight, layer.bias)
        grads = torch.autograd.grad(y.sum(), targets)
        expected_y = ref(x)
        expected_grads = torch.autograd.grad(expected_y.sum(), (x, ref.weight, ref.bias))
        for actual, expected in zip((y, *grads), (expected_y, *expected_grads)):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
