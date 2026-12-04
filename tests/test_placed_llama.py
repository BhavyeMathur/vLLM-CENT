"""Run a complete tiny Llama through placed Device IR and the CENT simulator."""

import unittest

import torch
from torch import Tensor

from examples.tiny_llama import TinyLlamaDemo, build_demo, reference_forward
from vllm_cent.cent import render_text_program
from vllm_cent.ir import value_names
from vllm_cent.legalize import LowerToDevice
from vllm_cent.placed import PlacedArtifact, compile_device, reference_device
from vllm_cent.runtime import CentNamedScalars


class PlacedLlamaTests(unittest.TestCase):
    """Verify full logits, cache writes and reuse of a compiled program."""

    def test_full_model_and_rebinding(self) -> None:
        """Compile once per cache shape, then bind two independent weight sets."""
        for context in (1, 3):
            with self.subTest(context=context):
                original = build_demo(seed=7, context=context)
                spec = reference_device()
                device = LowerToDevice(spec).run_on_function(original.semantic_ir)
                artifact = compile_device(device, spec)
                self.assertEqual(len(device.results), 5)
                self.assertEqual(device.results[0].type.shape, (1, 1, 16))
                program = artifact.executable.program
                first_logits: tuple[float, ...] | None = None
                for seed in (7, 19):
                    with self.subTest(seed=seed):
                        demo = (
                            original
                            if seed == 7
                            else build_demo(seed=seed, context=context)
                        )
                        actual = self._check_execution(artifact, demo)
                        # Compilation is independent of numerical weight and
                        # cache values; the exact same program runs both sets.
                        self.assertIs(artifact.executable.program, program)
                        if first_logits is None:
                            first_logits = actual[0].values
                        else:
                            self.assertNotEqual(first_logits, actual[0].values)
                # Reference services are valid simulator work but cannot be
                # passed off as commands with physical CENT encodings.
                with self.assertRaisesRegex(ValueError, "no physical instruction"):
                    render_text_program(program)

    def _check_execution(
        self, artifact: PlacedArtifact, demo: TinyLlamaDemo
    ) -> tuple[CentNamedScalars, ...]:
        """Compare every output and ensure neither execution changes inputs.

        Args:
            artifact: Previously compiled graph with this demo's tensor shapes.
            demo: Fresh numerical weights, token IDs, positions and cache values.

        Returns:
            Simulator outputs, allowing the caller to check that rebinding
            different inputs really changes the logits.
        """
        before = tuple(tensor.clone() for tensor in demo.arguments[2:])
        runtime_before = {
            name: value.clone() for name, value in demo.runtime_inputs.items()
        }
        inputs = tuple(
            CentNamedScalars(name=name, values=tuple(tensor.flatten().tolist()))
            for name, tensor in demo.runtime_inputs.items()
        )
        with torch.no_grad():
            expected = reference_forward(demo.model, *demo.arguments)
        actual = artifact.execute(inputs)
        self.assertEqual(len(actual), len(expected), "logits or cache output missing")
        names = value_names(artifact.request.function)
        for index, (observed, reference, value) in enumerate(
            zip(actual, expected, artifact.request.function.results, strict=True)
        ):
            with self.subTest(output=index, name=observed.name):
                self.assertEqual(observed.name, names[value])
                self.assertEqual(len(observed.values), reference.numel())
                numerical = torch.tensor(observed.values).reshape(reference.shape)
                torch.testing.assert_close(
                    numerical,
                    reference,
                    atol=2e-6,
                    rtol=2e-5,
                    msg=f"simulated output {index} ({observed.name}) differs from PyTorch",
                )
        self._assert_unchanged(before, demo.arguments[2:])
        for name, original in runtime_before.items():
            torch.testing.assert_close(
                original, demo.runtime_inputs[name], rtol=0, atol=0
            )
        return actual

    def _assert_unchanged(
        self, before: tuple[Tensor, ...], after: tuple[Tensor, ...]
    ) -> None:
        """Check that both implementations preserve the caller's cache arrays.

        Args:
            before: Copies taken before the reference and simulator execute.
            after: The caller's original key/value cache arrays.
        """
        for index, (original, current) in enumerate(zip(before, after, strict=True)):
            torch.testing.assert_close(
                original,
                current,
                rtol=0,
                atol=0,
                msg=f"execution mutated caller-owned cache {index}",
            )
