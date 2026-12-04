"""Check tensor services through simulated memory and atomic instruction execution."""

import math
import unittest
from dataclasses import replace

from vllm_cent.cent import (
    CentHardwareSpec,
    CentInstruction,
    CentProgram,
    CentSharedBufferAddress,
    render_instruction,
)
from vllm_cent.cent.aim import render_aim_instruction
from vllm_cent.cent.tensor_reference import (
    BinaryFunction,
    ReductionFunction,
    ReferenceBinary,
    ReferenceCacheWrite,
    ReferenceEmbedding,
    ReferenceExp,
    ReferenceGqaQK,
    ReferenceGqaSV,
    ReferenceRmsNorm,
    ReferenceRowBroadcast,
    ReferenceRowReduction,
)
from vllm_cent.simulator import CentExecutionFault, CentUninitializedReadError
from vllm_cent.simulator.execution import execute_program
from vllm_cent.simulator.state import CentDeviceState


def address(slot: int) -> CentSharedBufferAddress:
    """Return a Shared Buffer address in slot units."""
    return CentSharedBufferAddress(slot=slot)


class TensorReferenceTests(unittest.TestCase):
    """Exercise dynamic indexing, token-first attention, padding, and failures."""

    def setUp(self) -> None:
        """Create two-lane slots so odd logical tensor widths exercise padding."""
        self.state = CentDeviceState(
            hardware=CentHardwareSpec(
                num_channels=1,
                num_banks=4,
                dram_rows=2,
                dram_columns=8,
                burst_length=2,
                accumulator_slots_per_bank=2,
                sigmoid_activation_function_id=0,
                shared_buffer_slots=128,
            )
        )

    def write(self, slot: int, values: tuple[float, ...]) -> None:
        """Load logical values and zero their final slot's unused lane."""
        self.state.write_shared_buffer(
            address(slot), values + (0.0,) * (-len(values) % 2)
        )

    def read(self, slot: int, count: int) -> tuple[float, ...]:
        """Read a logical prefix without requiring padding in the expected answer."""
        return self.state.read_shared_buffer_values(address(slot), value_count=count)

    def run_commands(self, *commands: CentInstruction) -> None:
        """Validate and execute commands against this test's existing memory."""
        execute_program(
            CentProgram(hardware=self.state.hardware, instructions=commands), self.state
        )

    def test_embedding_gathers_rows_and_zeros_padding(self) -> None:
        """Token IDs select whole rows; odd output lengths leave a zero lane."""
        self.write(0, (2.0,))
        self.write(2, tuple(float(i) for i in range(9)))
        self.run_commands(
            ReferenceEmbedding(
                indices=address(0),
                weights=address(2),
                destination=address(8),
                index_count=1,
                vocabulary_size=3,
                width=3,
            )
        )
        self.assertEqual(self.read(8, 4), (6.0, 7.0, 8.0, 0.0))

    def test_invalid_late_index_preserves_destination(self) -> None:
        """A valid first token cannot commit before a later invalid index fails."""
        self.write(0, (1.0, 0.5))
        self.write(2, (10.0, 20.0))
        self.write(4, (91.0, 92.0))
        command = ReferenceEmbedding(
            indices=address(0),
            weights=address(2),
            destination=address(4),
            index_count=2,
            vocabulary_size=2,
            width=1,
        )
        with self.assertRaises(CentExecutionFault):
            self.run_commands(command)
        self.assertEqual(self.read(4, 2), (91.0, 92.0))

    def test_cache_write_preserves_input_and_other_positions(self) -> None:
        """Each batch updates its own selected token; the source cache survives."""
        cache = tuple(float(i) for i in range(12))
        self.write(0, cache)
        self.write(8, (90.0, 91.0, 80.0, 81.0))
        self.write(12, (2.0, 0.0))
        self.run_commands(
            ReferenceCacheWrite(
                cache=address(0),
                new=address(8),
                positions=address(12),
                destination=address(16),
                batch_count=2,
                context_count=3,
                token_count=1,
                head_count=1,
                head_dim=2,
            )
        )
        self.assertEqual(
            self.read(16, 12),
            (0.0, 1.0, 2.0, 3.0, 90.0, 91.0, 80.0, 81.0, 8.0, 9.0, 10.0, 11.0),
        )
        self.assertEqual(self.read(0, 12), cache)

    def test_grouped_qk_and_sv_use_token_first_layout(self) -> None:
        """Four query heads share two KV heads, across two query/cache tokens."""
        query = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
        key = (2.0, 10.0, 3.0, 20.0)
        self.write(0, query)
        self.write(8, key)
        self.run_commands(
            ReferenceGqaQK(
                query=address(0),
                key=address(8),
                destination=address(16),
                batch_count=1,
                query_count=2,
                context_count=2,
                query_heads=4,
                kv_heads=2,
                head_dim=1,
                scale=0.5,
            )
        )
        self.assertEqual(
            self.read(16, 16),
            (
                1.0,
                1.5,
                2.0,
                3.0,
                15.0,
                30.0,
                20.0,
                40.0,
                5.0,
                7.5,
                6.0,
                9.0,
                35.0,
                70.0,
                40.0,
                80.0,
            ),
        )
        self.write(32, (0.25, 0.75) * 8)
        self.run_commands(
            ReferenceGqaSV(
                probabilities=address(32),
                value=address(8),
                destination=address(48),
                batch_count=1,
                query_count=2,
                context_count=2,
                query_heads=4,
                kv_heads=2,
                head_dim=1,
            )
        )
        self.assertEqual(self.read(48, 8), (2.75, 2.75, 17.5, 17.5) * 2)

    def test_decomposed_softmax_matches_known_rows(self) -> None:
        """Max, broadcast, subtract, exp, sum, and divide compose correctly."""
        self.write(0, (0.0, 0.0, 0.0, math.log(2), math.log(3), 0.0))
        self.run_commands(
            ReferenceRowReduction(
                source=address(0),
                destination=address(4),
                row_count=2,
                row_width=3,
                function=ReductionFunction.MAX,
            ),
            ReferenceRowBroadcast(
                source=address(4), destination=address(6), value_count=2, row_width=3
            ),
            ReferenceBinary(
                left=address(0),
                right=address(6),
                destination=address(10),
                value_count=6,
                function=BinaryFunction.SUBTRACT,
            ),
            ReferenceExp(source=address(10), destination=address(14), value_count=6),
            ReferenceRowReduction(
                source=address(14),
                destination=address(18),
                row_count=2,
                row_width=3,
                function=ReductionFunction.SUM,
            ),
            ReferenceRowBroadcast(
                source=address(18), destination=address(20), value_count=2, row_width=3
            ),
            ReferenceBinary(
                left=address(14),
                right=address(20),
                destination=address(24),
                value_count=6,
                function=BinaryFunction.DIVIDE,
            ),
        )
        for actual, expected in zip(
            self.read(24, 6), (1 / 3, 1 / 3, 1 / 3, 2 / 6, 3 / 6, 1 / 6), strict=True
        ):
            self.assertAlmostEqual(actual, expected)

    def test_rms_norm_optional_weights_and_inplace_read_snapshot(self) -> None:
        """RMSNorm uses logical row width and safely replaces an aliased input."""
        self.write(0, (3.0, 4.0, 0.0, 1.0, 1.0, 1.0))
        self.write(4, (1.0, 2.0, 3.0))
        command = ReferenceRmsNorm(
            source=address(0),
            scale=None,
            destination=address(8),
            row_count=2,
            row_width=3,
            epsilon=1e-5,
        )
        self.run_commands(command)
        unweighted = self.read(8, 6)
        self.run_commands(replace(command, scale=address(4), destination=address(0)))
        for index, actual in enumerate(self.read(0, 6)):
            self.assertAlmostEqual(actual, unweighted[index] * (index % 3 + 1))

    def test_bad_division_and_uninitialized_reads_are_atomic(self) -> None:
        """Late arithmetic errors and missing inputs cannot overwrite the result."""
        self.write(0, (4.0, 8.0))
        self.write(2, (2.0, 0.0))
        self.write(4, (99.0, 98.0))
        command = ReferenceBinary(
            left=address(0),
            right=address(2),
            destination=address(4),
            value_count=2,
            function=BinaryFunction.DIVIDE,
        )
        with self.assertRaises(CentExecutionFault):
            self.run_commands(command)
        self.assertEqual(self.read(4, 2), (99.0, 98.0))
        with self.assertRaises(CentUninitializedReadError):
            self.run_commands(replace(command, right=address(30)))
        self.assertEqual(self.read(4, 2), (99.0, 98.0))

    def test_capacity_and_physical_encoding_are_rejected(self) -> None:
        """Reference execution must never imply that these are physical opcodes."""
        command = ReferenceExp(source=address(0), destination=address(1), value_count=2)
        for render in (render_instruction, render_aim_instruction):
            with self.assertRaises(ValueError):
                render(command)
        with self.assertRaises(ValueError):
            self.run_commands(replace(command, destination=address(128)))

    def test_qk_vectors_and_multiple_batches_do_not_mix(self) -> None:
        """Two-component dot products use the matching batch's keys only."""
        self.write(0, (1.0, 2.0, 3.0, 4.0))
        self.write(4, (5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0))
        self.run_commands(
            ReferenceGqaQK(
                query=address(0),
                key=address(4),
                destination=address(12),
                batch_count=2,
                query_count=1,
                context_count=2,
                query_heads=1,
                kv_heads=1,
                head_dim=2,
                scale=1.0,
            )
        )
        self.assertEqual(self.read(12, 4), (17.0, 23.0, 67.0, 81.0))

    def test_maximum_propagates_nan_in_any_column(self) -> None:
        """The reduction cannot hide a non-leading NaN through Python max."""
        self.write(0, (1.0, float("nan"), 2.0, 3.0))
        self.run_commands(
            ReferenceRowReduction(
                source=address(0),
                destination=address(4),
                row_count=2,
                row_width=2,
                function=ReductionFunction.MAX,
            )
        )
        first, second = self.read(4, 2)
        self.assertTrue(math.isnan(first))
        self.assertEqual(second, 3.0)
