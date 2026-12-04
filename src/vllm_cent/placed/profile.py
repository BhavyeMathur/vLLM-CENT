"""Supply an explicit software-reference target for small numerical examples."""

from ..activations import ActivationKind
from ..device import (
    CentArchitecture,
    DeviceCapability,
    DeviceSpec,
    TargetDescriptor,
    TraceFormat,
)
from ..ir import DType, Operation
from ..ir.device import (
    DeviceBroadcastOp,
    DeviceCopyOp,
    DeviceTransferOp,
    PIMEmbeddingOp,
    PIMCacheWriteOp,
    PIMGemvOp,
    PIMQKOp,
    PIMSVOp,
    PNMActivationOp,
    PNMAddOp,
    PNMDivOp,
    PNMExpOp,
    PNMMaxOp,
    PNMMulOp,
    PNMRMSNormOp,
    PNMRopeOp,
    PNMSubOp,
    PNMSumOp,
)

__all__ = ["REFERENCE_TARGET_ID", "reference_device"]

REFERENCE_TARGET_ID = "cent_reference"


def reference_device() -> DeviceSpec:
    """Return a small CENT geometry with declared software reference services.

    This is an FP32 functional target, not the paper's BF16 device profile.
    Softmax and SiLU deliberately decompose into visible smaller operations.
    Integer transfers use numerical scalar cells, not a physical int64 ABI.

    Returns:
        Target with four banks, 256 values per row, and ample staging space.
    """
    floating = frozenset({DType.FP32})
    ops: dict[type[Operation], frozenset[DType]] = dict.fromkeys(
        (
            DeviceBroadcastOp,
            DeviceCopyOp,
            PIMEmbeddingOp,
            PIMCacheWriteOp,
            PIMGemvOp,
            PIMQKOp,
            PIMSVOp,
            PNMActivationOp,
            PNMAddOp,
            PNMDivOp,
            PNMExpOp,
            PNMMaxOp,
            PNMMulOp,
            PNMRMSNormOp,
            PNMRopeOp,
            PNMSubOp,
            PNMSumOp,
        ),
        floating,
    )
    ops[DeviceTransferOp] = frozenset({DType.FP32, DType.INT32, DType.INT64})
    return DeviceSpec(
        name="tiny_cent_fp32_reference",
        target=TargetDescriptor(
            target_id=REFERENCE_TARGET_ID, trace_format=TraceFormat.AIM_TEXT_TRACE
        ),
        architecture=CentArchitecture(
            channels=1,
            banks_per_channel=4,
            banks_per_group=4,
            rows_per_bank=256,
            row_size=1024,
            burst_size=16,
            global_buffer_size=64,
            shared_buffer_size=131072,
            accumulators_per_bank=2,
        ),
        capabilities=DeviceCapability(
            ops=ops,
            pim_activations={ActivationKind.SIGMOID: 0},
            pnm_activations=frozenset({ActivationKind.SIGMOID}),
            pim_gemv_bias=False,
        ),
    )
