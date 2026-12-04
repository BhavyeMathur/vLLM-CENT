"""Numerical and export checks for the complete tiny model."""

import unittest

import torch

from examples.tiny_llama import build_demo, reference_forward
from vllm_cent.ir import EmbeddingOp


class TinyLlamaDemoTests(unittest.TestCase):
    """Check token-to-logits dataflow and the independent reference."""

    def test_full_model_export_and_reference(self) -> None:
        """Both decoder layers, final projection and caches survive export."""
        for context in (1, 3):
            with self.subTest(context=context), torch.no_grad():
                demo = build_demo(context=context)
                expected = reference_forward(demo.model, *demo.arguments)
                actual = demo.model(*demo.arguments)
                self.assertEqual(tuple(actual[0].shape), (1, 1, 16))
                self.assertEqual(len(actual), 5)
                for left, right in zip(actual, expected, strict=True):
                    torch.testing.assert_close(left, right, atol=1e-6, rtol=1e-5)
                self.assertIsInstance(demo.semantic_ir.operations[0], EmbeddingOp)
                self.assertEqual(len(demo.semantic_ir.results), 5)
                self.assertEqual(
                    set(demo.runtime_inputs),
                    {value.name for value in demo.semantic_ir.operands},
                )
                self.assertTrue(
                    any(
                        "layers.1" in (op.name_hint or "")
                        for op in demo.semantic_ir.operations
                    )
                )
                # Neither execution may overwrite the caller's cache arrays.
                for cache in demo.arguments[2:]:
                    self.assertEqual(torch.count_nonzero(cache[:, -1]).item(), 0)

    def test_repeatable_weights_and_input_validation(self) -> None:
        """The seed controls weights without changing the caller's RNG state."""
        before = torch.random.get_rng_state().clone()
        first, second = build_demo(), build_demo()
        torch.testing.assert_close(before, torch.random.get_rng_state())
        for name, value in first.runtime_inputs.items():
            torch.testing.assert_close(value, second.runtime_inputs[name])
        for context in (0, 9):
            with self.assertRaisesRegex(ValueError, "context"):
                build_demo(context=context)
