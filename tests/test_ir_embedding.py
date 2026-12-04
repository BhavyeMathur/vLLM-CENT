"""Type and domain rules for indexed embedding-table reads."""

from dataclasses import replace
import unittest

from vllm_cent.ir import (
    DType,
    EmbeddingOp,
    ExecutionDomain,
    Replicate,
    Shard,
    TensorRole,
    TensorType,
    Value,
)
from vllm_cent.ir.device import PIMEmbeddingOp


class EmbeddingTests(unittest.TestCase):
    """Keep integer addresses separate from floating-point table elements."""

    def setUp(self) -> None:
        """Create a batch of token IDs and a vocabulary table."""
        self.indices = Value(TensorType((2, 1), DType.INT64, axes=("batch", "token")))
        self.table = Value(
            TensorType(
                (16, 8),
                DType.FP32,
                role=TensorRole.WEIGHT,
                axes=("vocabulary", "hidden"),
            )
        )

    def test_infers_hidden_axis_and_float_dtype(self) -> None:
        """The output appends hidden width without inheriting the weight role."""
        op = EmbeddingOp((self.indices, self.table))
        self.assertEqual(
            op.results[0].type,
            TensorType(
                (2, 1, 8),
                DType.FP32,
                axes=("batch", "token", "hidden"),
                placement=Replicate(),
            ),
        )

    def test_rejects_invalid_operands(self) -> None:
        """Reject floating IDs, nonmatrix tables and unsupported sharding."""
        cases = (
            (replace(self.indices.type, dtype=DType.FP32), self.table.type),
            (self.indices.type, TensorType((8,), DType.FP32)),
            (self.indices.type, replace(self.table.type, dtype=DType.INT64)),
            (
                self.indices.type,
                replace(
                    self.table.type,
                    placement=Shard("vocabulary"),
                    global_shape=(32, 8),
                ),
            ),
        )
        for indices, table in cases:
            with self.subTest(indices=indices, table=table):
                with self.assertRaises(ValueError):
                    EmbeddingOp((Value(indices), Value(table)))

    def test_device_requires_pim_operands(self) -> None:
        """Both IDs and weights must be moved to the selected domain first."""
        ids = Value(replace(self.indices.type, domain=ExecutionDomain.PIM))
        table = Value(replace(self.table.type, domain=ExecutionDomain.PIM))
        result = PIMEmbeddingOp((ids, table)).results[0]
        self.assertEqual(result.type.domain, ExecutionDomain.PIM)
        self.assertEqual(PIMEmbeddingOp.SEMANTIC, EmbeddingOp)
        with self.assertRaisesRegex(ValueError, "insert device.transfer"):
            PIMEmbeddingOp(
                (Value(replace(ids.type, domain=ExecutionDomain.PNM)), table)
            )
