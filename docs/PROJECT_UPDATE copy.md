# vLLM-CENT: Compiler and Simulator Project Update

**As of October 15, 2026**  
**Scope:** Current repository working tree, including changes not yet committed.

## Executive summary

The project now has a working compiler pipeline from a typed tensor graph to an
executable sequence of CENT instructions. The pipeline separates the mathematical
calculation, logical device partitioning, device operations, storage mapping,
and final instruction generation. Each boundary validates the preceding stage.
A compiled program can be reused with new tensor values without recompilation.

The compiler numerically supports addition, multiplication, copy, reshape,
bias-free Linear/matrix-vector multiplication, RMS normalization, common
activation functions, softmax, a Llama-style gated feed-forward subgraph, and
attention over supplied query/key/value tensors. These operations can be composed
into larger graphs. Tests check both individual operations and compositions,
including preservation of intermediate values and reuse of temporary storage.

The main qualification is the execution target. Linear, normalization, nonlinear
functions, and attention require an explicit **reference execution mode**. This
mode combines CENT transfers and arithmetic with typed software services for
packing, accumulator access, and nonlinear math. It makes the complete
calculation executable and inspectable while physical command encodings and
runtime details remain unresolved. Those services cannot be exported as physical
CENT instructions or AiM timing traces.

The current result is therefore a numerically tested compiler and functional
simulation foundation. It is not yet a complete model-serving system: persistent
weights, KV-cache updates, full transformer blocks, distributed execution, and
vLLM worker integration remain future work. Native MLIR is currently an optional
frontend for addition and multiplication; the middle compiler stages are typed
Python objects, not registered native MLIR dialects.

Latest full validation: **334 passing tests**, including native MLIR and an
external PyTorch attention oracle; **98% branch-enabled coverage**; passing lint,
formatting, strict type checking, and whitespace checks. These results establish
correctness within the implemented reference model, not hardware timing or
bit-exact numerical agreement with a chip.

## 1. Compiler organization

An intermediate representation (IR) records a calculation at a particular level
of detail. Lowering converts one representation into a more concrete one.

```text
Python SemanticGraph                 Native MLIR func/arith input
        │                                     │
        │                            import supported add/multiply
        └──────────────────┬──────────────────┘
                           ▼
                     SemanticGraph
                           │ shard(graph, parallel)
                           ▼
                      ShardedGraph
                           │ legalize(sharded, capabilities)
                           ▼
                       DeviceGraph
                           │ MappingRequest + manual/provider mapping
                           ▼
                       MappingPlan
                           │ lower_target(request, mapping)
                           ▼
                      TargetProgram
                           │ allocate_storage / emit_program
                           ▼
                 CentProgram + execution manifest
                           │ logical shapes and binding rules
                           ▼
                     CompiledArtifact
                           │ bind new input values / execute
                           ▼
                  Named numerical output values
```

The representations are immutable typed Python dataclasses. The mapping plan is
an explicit planning object alongside the IRs; allocation returns concrete
storage records. The final artifact retains Target IR, which in turn retains the
mapping and earlier graphs for inspection.

| Boundary | Information introduced | Important checks |
| --- | --- | --- |
| Semantic | Tensor names, shapes, operation meaning, requested outputs | Unique definitions, valid shapes, inputs produced before use |
| Sharded | Which part of each tensor belongs to each logical device | Equal partitions, complete ownership, supported partitioning |
| Device | Supported operation kinds, storage space, operation dependencies | Required capabilities and agreement with the source graph |
| Mapping | Execution order, named buffers, accumulator registers | Dependency order, capacity, constraints, safe storage reuse |
| Target | Concrete implementation commands, tile sizes, temporary storage requirements | Commands agree with the checked mapping |
| Allocation/emission | Buffer addresses and ordered CENT/reference instructions | Address bounds, transfer sizes, instruction validity |
| Artifact/runtime | Logical signatures and physical input/output regions | Exact input names/counts, padding, artifact consistency |

## 2. Input API: describe math first, supply values later

The primary API accepts a `SemanticGraph`. It contains shapes and names, not
actual tensor data or hardware addresses. Each operation reads named inputs and
produces one named result. An optional `block` string preserves the originating
model-block label through lowering.

The core data fields are:

```text
TensorType(shape: tuple[int, ...], dtype: ScalarType = F32)
Value(name: str, type: TensorType)

SemanticGraph(
    inputs: tuple[Value, ...],
    operations: tuple[Operation, ...],
    outputs: tuple[str, ...],
)

Operation base fields:
    name: str
    inputs: tuple[str, ...]
    output: Value
    block: str = ""
```

`Operation` is abstract. Callers construct concrete types such as `AddOperation`,
`LinearOperation`, or `RmsNormOperation`. Operation-specific parameters stay on
those types: for example, only RMSNorm owns `epsilon`; an activation owns its
`function`; attention owns its masking and scaling choices.

Shapes are static and dimensions must be positive; `()` represents a scalar.
The only semantic element type is currently `ScalarType.F32`. This is a frontend
type declaration: the functional simulator uses Python floats and does not
reproduce F32 rounding exactly.

### A complete input example

The following graph computes `z = x + y`, followed by `out = z + y`:

```python
from vllm_cent.pipeline.ir import SemanticGraph, TensorType, Value
from vllm_cent.pipeline.operations import AddOperation

vector = TensorType((3,))
graph = SemanticGraph(
    inputs=(Value("x", vector), Value("y", vector)),
    operations=(
        AddOperation(
            name="add0", inputs=("x", "y"), output=Value("z", vector)
        ),
        AddOperation(
            name="add1", inputs=("z", "y"), output=Value("out", vector)
        ),
    ),
    outputs=("out",),
)
```

Input tuple order defines argument order. Operation order must respect data
availability. Output tuple order defines result order. Listing an input or an
intermediate in `outputs` requires the compiler to preserve that value too.

### Select a target and compile

This small geometry is an executable teaching example, **not a physical chip
specification**. A Shared Buffer slot holds two scalar positions in this example.

```python
from vllm_cent.cent import CentHardwareSpec
from vllm_cent.pipeline import CentTargetProfile, compile_graph

target = CentTargetProfile(
    name="example",
    hardware=CentHardwareSpec(
        num_channels=1,
        num_banks=4,
        dram_rows=1,
        dram_columns=4,
        burst_length=2,
        accumulator_slots_per_bank=2,
        sigmoid_activation_function_id=0,
        global_buffer_columns=4,
        shared_buffer_slots=64,
    ),
    max_accumulate_slots=2,
)
artifact = compile_graph(graph, target)
```

`sigmoid_activation_function_id=0` is a test configuration value; it is not a
verified physical sigmoid encoding. Reference activation selection uses a
separate mathematical enum.

The complete compilation entry point is:

```text
compile_graph(
    graph: SemanticGraph,
    target: CentTargetProfile,
    *,
    parallel: ParallelPlan | None = None,
    capabilities: CapabilityProfile | None = None,
    mapping: MappingPlan | None = None,
    mapper: MappingProvider = baseline_mapping,
    constraints: tuple[ValuePlacement, ...] = (),
) -> CompiledArtifact
```

Defaults keep tensors whole on device zero, enable implemented capabilities,
and use the baseline mapper. A supplied `mapping` bypasses `mapper`; both paths
must satisfy the same validation and placement constraints. `MappingProvider`
is a callable taking a `MappingRequest` and returning a `MappingPlan`.

For operations requiring reference services, explicitly opt in:

```python
from dataclasses import replace
from vllm_cent.pipeline import ExecutionContract

reference_target = replace(
    target, execution_contract=ExecutionContract.REFERENCE
)
```

### Optional native MLIR input

`vllm_cent.pipeline.compile_mlir(text, target)` imports a supported native MLIR
function and then follows the same pipeline. For example:

```mlir
module {
  func.func @main(%x: tensor<3xf32>, %y: tensor<3xf32>) -> tensor<3xf32> {
    %z = arith.addf %x, %y : tensor<3xf32>
    %out = arith.addf %z, %y : tensor<3xf32>
    return %out : tensor<3xf32>
  }
}
```

The bridge currently supports static F32 tensor `arith.addf` and `arith.mulf`.
It uses native parsing and verification and offers native canonicalization and
common-subexpression elimination through `ir_mlir.optimize_mlir`. Unsupported
operations, dynamic shapes, fast-math assumptions, and explicit rounding modes
are rejected. There is no general PyTorch importer or native CENT dialect yet.

## 3. Middle representations: the same example at each stage

The examples below show actual fields and values from the implemented pipeline.
Schema blocks describe fields rather than defining new classes. Python examples
continue from the graph and target above.

### 3.1 Sharded IR: who owns which elements?

```python
from vllm_cent.pipeline.ir import ParallelPlan, shard

sharded = shard(graph, ParallelPlan(device_ids=(0,), shard_axis=0))
```

The representation keeps the original graph and one graph per logical device:

```text
ParallelPlan(device_ids: tuple[int, ...] = (0,), shard_axis: int = 0)
ShardedGraph(source: SemanticGraph, parallel: ParallelPlan,
             shards: tuple[RankGraph, ...])
RankGraph(rank: int, device_id: int, graph: SemanticGraph,
          values: tuple[ShardedValue, ...])
ShardedValue(global_value: Value, local_value: Value,
             axis: int, start: int, stop: int)
```

A rank is a device's position in `device_ids`. With one device, the graph and
shapes remain unchanged. For `x`, the ownership record is:

```text
ShardedValue(
    global_value=Value("x", TensorType((3,))),
    local_value=Value("x", TensorType((3,))),
    axis=-1, start=0, stop=3,
)
```

`axis=-1` denotes whole-tensor ownership; its interval covers flattened elements.
For a separate six-element pointwise graph, a two-device plan along axis zero
would give each device shape `(3,)`, with intervals `[0, 3)` and `[3, 6)`.

Multi-rank addition, multiplication, and copy can be represented and verified.
The current executable backend still requires one rank on logical device zero.
This stage does not implement distributed execution or communication.

### 3.2 Device IR: which supported operation implements the math?

```python
from vllm_cent.pipeline.ir import CapabilityProfile, legalize

device = legalize(sharded, CapabilityProfile())
```

```text
DeviceGraph(source: ShardedGraph, capabilities: CapabilityProfile,
            ranks: tuple[DeviceRankGraph, ...])
DeviceRankGraph(rank: int, device_id: int, inputs: tuple[Value, ...],
                operations: tuple[DeviceOperation, ...], outputs: tuple[str, ...])
DeviceOperation(name, kind, inputs, output, dependencies,
                memory_space=MemorySpace.SHARED_BUFFER, block="")
```

The two additions become these operation records; values are shown in
constructor notation with defaults made explicit:

```text
DeviceOperation(
    name="add0", kind=DeviceOperationKind.PNM_ADD,
    inputs=("x", "y"), output=Value("z", TensorType((3,))),
    dependencies=(), memory_space=MemorySpace.SHARED_BUFFER, block="",
)
DeviceOperation(
    name="add1", kind=DeviceOperationKind.PNM_ADD,
    inputs=("z", "y"), output=Value("out", TensorType((3,))),
    dependencies=("add0",), memory_space=MemorySpace.SHARED_BUFFER, block="",
)
```

The second calculation explicitly depends on the first. `PNM_ADD` identifies
addition in processing-near-memory logic. `SHARED_BUFFER` identifies a storage
space, not an address.

The current operation kinds are `PNM_ADD`, `PIM_MULTIPLY`, `COPY`, `RESHAPE`,
`LINEAR`, `RMS_NORM`, `ACTIVATION`, `SOFTMAX`, and `ATTENTION`.
`DeviceRmsNormOperation` adds `epsilon`, `DeviceActivationOperation` adds
`function`, and `DeviceAttentionOperation` adds `causal`,
`query_position_offset`, and `scale` to the common fields.

`CapabilityProfile.supported_operations` is the allowed set. It contains no bank
counts or capacities. At present, composite operations such as attention remain
single Device IR operations; their detailed decomposition occurs in later
emission. Device IR is not yet a full component-by-component transfer graph.

### 3.3 Mapping: choose order and storage reuse

```python
from vllm_cent.pipeline import MappingRequest, baseline_mapping

request = MappingRequest(graph=device, target=target)
mapping = baseline_mapping(request)
```

```text
MappingRequest(graph: DeviceGraph, target: CentTargetProfile,
               constraints: tuple[ValuePlacement, ...] = ())
MappingPlan(placements: tuple[ValuePlacement, ...], schedule: tuple[str, ...],
            accumulators: tuple[AccumulatorPlacement, ...] = ())
ValuePlacement(value: str, storage: str)
AccumulatorPlacement(operation: str, register: int)
```

For the running example, the actual baseline plan is:

```text
MappingPlan(
    placements=(
        ValuePlacement(value="x", storage="x"),
        ValuePlacement(value="y", storage="y"),
        ValuePlacement(value="z", storage="x"),
        ValuePlacement(value="out", storage="x"),
    ),
    schedule=("add0", "add1"),
    accumulators=(),
)
```

Here `"x"` is also the name of a storage object. Once `add0` consumes the original
`x`, that storage can hold `z`; after `add1`, it holds `out`. `y` must remain
available for both additions. If the graph also returned the original `x`, this
reuse would be invalid and a preservation copy would be necessary.

Linear and attention additionally require an accumulator assignment, such as
`AccumulatorPlacement(operation="projection", register=0)`. The target's
register capacity is checked. The baseline is deterministic and reuses expired
same-sized storage; it does not search for an optimal mapping or define a cost
model. Current mapping fields do not express general topology, fusion, or
arbitrary bank placement.

### 3.4 Target IR: express the implementation before assigning addresses

```python
from vllm_cent.pipeline import lower_target

target_ir = lower_target(request, mapping)
```

```text
TargetProgram(
    request: MappingRequest,
    mapping: MappingPlan,
    commands: tuple[TargetCommand | LinearCommand | RmsNormCommand |
                    ActivationCommand | SoftmaxCommand | AttentionCommand, ...],
    reference_workspace: ReferenceWorkspace | None = None,
)
TargetCommand(kind, source: str, destination: str,
              slot_count: int, operation: str)
ReferenceWorkspace(name: str, slot_count: int)
```

For the running example, `target_ir.commands` is:

```text
(
    TargetCommand(kind=TargetCommandKind.ACCUMULATE,
                  source="y", destination="x", slot_count=2, operation="add0"),
    TargetCommand(kind=TargetCommandKind.ACCUMULATE,
                  source="y", destination="x", slot_count=2, operation="add1"),
)
```

`ACCUMULATE` means `destination += source`. Three logical elements occupy two
two-lane slots, so the physical operation covers four lanes, including padding.
The storage names still have no numeric addresses. The other basic command kinds
are `COPY` and `MULTIPLY`; the latter means `destination *= source`.

Composite commands retain the information their emitters need:

| Command | Fields, in addition to its source operation name `operation` |
| --- | --- |
| `LinearCommand` | `source`, `weights`, `destination`, `input_width`, `output_width`, `batch_count`, `accumulation_register`, `tile_width`, `channel`, `bank_count` |
| `RmsNormCommand` | `source`, `scale` (learned-weight storage), `destination`, `width`, `batch_count`, `epsilon`, `tile_slots` |
| `ActivationCommand` | `source`, `destination`, `value_count`, `function` |
| `SoftmaxCommand` | `source`, `destination`, `row_count`, `row_width` |
| `AttentionCommand` | `query`, `key`, `value`, optional `mask`, `shared_mask`, `destination`, `batch_count`, `query_heads`, `kv_heads`, `query_count`, `key_count`, `query_width`, `value_width`, resolved `scale`, `causal`, `query_position_offset`, `accumulation_register`, `query_tile_width`, `value_tile_width`, `channel`, `bank_count` |

These commands distinguish tensor dimensions from hardware tile sizes. For
example, `LinearCommand.tile_width` is the number of scalar values staged at once,
whereas `input_width` is the complete vector width. `reference_workspace` reserves
the maximum temporary space needed by sequential commands, allowing them to
reuse one reservation rather than summing their individual requirements.

### 3.5 Allocation: replace storage names with addresses

```python
from vllm_cent.pipeline import allocate_storage

allocations = allocate_storage(target_ir)
```

The actual result is:

```text
(
    AllocatedStorage(name="x", start=CentSharedBufferAddress(slot=0), slot_count=2),
    AllocatedStorage(name="y", start=CentSharedBufferAddress(slot=2), slot_count=2),
)
```

`x` occupies slots 0–1; `y` occupies slots 2–3. Reference working space, when
needed, is allocated after graph storage and included in capacity checks. The
current pipeline keeps graph tensors in the Shared Buffer. Copies and products
use exclusively owned temporary DRAM row-zero storage; there is no general
persistent DRAM allocator yet.

## 4. Final output: instructions plus a reusable binding contract

The compiler returns a `CompiledArtifact`, not just assembly text:

```text
CompiledArtifact(
    version: int,                         # currently 1
    inputs: tuple[Value, ...],             # logical names and shapes
    outputs: tuple[Value, ...],
    target_ir: TargetProgram,
    executable: CentExecutable,
)
CentExecutable(program: CentProgram, manifest: CentExecutionManifest)
CentProgram(hardware: CentHardwareSpec, instructions: tuple[CentInstruction, ...])
CentExecutionManifest(inputs: tuple[CentInputBinding, ...],
                      outputs: tuple[CentOutputBinding, ...])
```

Each binding associates a name with a physical region. In this pipeline those
regions are `CentSharedBufferRegion(address, scalar_count)`. The lower-level
runtime also supports DRAM and Global Buffer input/output regions.

### Concrete emitted instructions

The running example emits exactly:

```text
Accumulate(operation_size=2,
           destination=CentSharedBufferAddress(slot=0),
           source=CentSharedBufferAddress(slot=2))
Accumulate(operation_size=2,
           destination=CentSharedBufferAddress(slot=0),
           source=CentSharedBufferAddress(slot=2))
```

`render_text_program(artifact.executable.program)` produces the paper-oriented
text below. This rendering is readable assembly, not a binary hardware image:

```text
ACC 2 0 2
ACC 2 0 2
```

The fields are operation size in slots, destination slot, and source slot. The
manifest loads `x` at slot 0 and `y` at slot 2, each with four physical scalars,
and reads `out` from slot 0 with four physical scalars.

### Bind values and obtain results

```python
from vllm_cent.runtime import CentNamedScalars

outputs = artifact.execute((
    CentNamedScalars(name="x", values=(1.0, 2.0, 3.0)),
    CentNamedScalars(name="y", values=(10.0, 20.0, 30.0)),
))
assert outputs == (
    CentNamedScalars(name="out", values=(21.0, 42.0, 63.0)),
)
```

The caller provides flattened row-major values, with the final dimension varying
fastest. Input names may arrive in any order but must match exactly. `bind()`
checks logical counts and appends padding: `x` becomes `(1, 2, 3, 0)` and `y`
becomes `(10, 20, 30, 0)`. `execute()` runs the functional simulator and removes
the known padding from returned values. Outputs remain flat tuples; their shapes
are available in `artifact.outputs`.

For explicit tracing, call `artifact.bind(inputs)`, replace the returned request's
configuration with `CentSimulatorConfiguration(trace_level=CentTraceLevel.SUMMARY)`,
and pass it to `execute_functionally`. This lower-level result contains raw,
padded outputs, an instruction count, and per-instruction read/write regions.

### What reference-mode output looks like

Reference-mode graphs produce the same artifact structure, but their instruction
sequence combines ordinary CENT instructions with explicitly named reference
services. A Linear operation expands into input/weight staging, accumulator
initialization, tiled `MacAllBanks` operations, accumulator readback, and output
gathering. An attention operation repeats two such products per query, with
explicit score scaling/masking and softmax between them.

Examples of software services are `InitializeAccumulator`, `ReadAccumulator`,
`ReferenceCopy`, `ReferenceTranspose`, `ReferenceReduceSum`,
`ReferenceRmsScale`, `ReferenceActivation`, and `ReferenceSoftmax`. They remain
visible typed instructions; there is no hidden whole-attention host call.
Both physical serializers reject these services. The AiM timing adapter also
rejects ordinary instructions or operands that its trace format cannot represent;
for example, the running example's PNM `ACC` is not supported by that adapter.

## 5. Current compiler capabilities

“Standard” below means no additional reference-service opt-in is needed. It does
not imply bit-exact hardware simulation or compatibility with every exporter.

| Operation/API | Mathematical behavior and shape | Current boundary |
| --- | --- | --- |
| `AddOperation` | Elementwise `x + y` | Equal shapes; standard mode |
| `MultiplyOperation` | Elementwise `x * y`; repeated input gives squaring | Equal shapes; no implicit broadcasting; standard mode |
| `CopyOperation` | Same values under a new name | May reuse storage and emit no transfer; standard mode |
| `ReshapeOperation` | New shape, same flat element order and count | Contiguous only; one rank; standard mode |
| `LinearOperation` | `x[..., I] @ weights[O, I].T` → `[..., O]` | No bias; reference mode; leading dimensions become repeated GEMVs |
| `RmsNormOperation` | Per last-axis row: `x * gamma / sqrt(mean(x²) + epsilon)` | `gamma` has shape `[I]`; positive finite `epsilon`; reference mode |
| `ActivationOperation` | ReLU, sigmoid, tanh, SiLU, exact-formula GELU, tanh-approximate GELU | Shape preserving; explicit `ActivationKind`; reference mode |
| `SoftmaxOperation` | Stable normalization over the last dimension | Negative infinity can mask entries; rejects NaN, positive infinity, and fully masked rows; reference mode |
| `AttentionOperation` / `build_attention_graph` | Scaled dot-product attention over supplied Q/K/V | Batches, grouped heads, masks, causal offsets; reference mode |
| `build_feed_forward_graph` | RMSNorm → gate/up Linear → SiLU/product → down Linear → residual | Complete Llama-style feed-forward subgraph; reference mode |

There is no general matrix-matrix semantic operation. Linear accepts multiple
input rows but executes them as separate matrix-vector products. General
broadcasting, reduction, transpose, and strided-view semantic operations are not
yet exposed; internal reference helpers implement the specific steps needed by
normalization and attention.

### Attention API and boundaries

```python
from vllm_cent.graphs import build_attention_graph

attention_graph = build_attention_graph(
    query_shape=(1, 4, 2, 3),
    key_shape=(1, 2, 5, 3),
    value_shape=(1, 2, 5, 7),
    mask_shape=(2, 5),
    causal=True,
    query_position_offset=3,
    scale=None,
)
```

Shapes use `[batch, heads, sequence, features]`. The returned graph expects
`query`, `key`, `value`, and, here, `mask`; it returns `output` of shape
`(1, 4, 2, 7)`. This is a graph-construction example: compilation additionally
requires sufficient target memory for all tensors and working space.

Query heads 0–1 share KV head 0; heads 2–3 share KV head 1. The query-head count
must be divisible by the KV-head count. The formula for each query head is:

```text
scores = (Q @ K.T) * scale + additive_mask
probabilities = softmax(scores after applying the causal mask)
output = probabilities @ V
```

`scale=None` means `1 / sqrt(key_width)`. Masks may have shared shape `[L, S]`
or full shape `[B, Hq, L, S]`; entries are finite additive biases or negative
infinity. Boolean masks and other broadcast shapes are unsupported. Causal
query `q` may read key `k` only if `k <= query_position_offset + q`; the example
therefore exposes four keys to its first query and five to its second.

The caller supplies already-projected Q/K/V and any required positional rotation.
There is no dropout, hidden cache update, head merging, or output projection.
Keys and transposed values are reused per KV head, and only one query's score
row is needed at a time. Nevertheless, all graph tensors and the temporary
buffers must fit in the Shared Buffer; long-context streaming is not implemented.

### Feed-forward API

```text
models.llama.build_feed_forward_graph(
    model: LlamaModelSpec, *, epsilon: float,
    batch_shape: tuple[int, ...] = (), block: str = "feed_forward",
) -> SemanticGraph
```

For hidden width `H`, intermediate width `F`, and optional leading batch shape,
the inputs are `x: [*batch_shape, H]`, `norm_weight: [H]`,
`gate_weight: [F, H]`, `up_weight: [F, H]`, and `down_weight: [H, F]`.
The result has the same shape as `x`. Weights are ordinary runtime inputs, not
persistent device-resident allocations.

## 6. Functional simulator

The simulator executes instructions against explicit device state: DRAM rows,
Shared Buffer lanes, per-channel Global Buffers, and bank registers. It checks
that reads refer to initialized values and that accesses fit the target geometry.
It does not silently fill missing compiler inputs with zeros.

Supported physical-instruction behavior includes single-bank reads/writes,
Global Buffer writes, bank/Global Buffer copies, elementwise multiplication,
Shared Buffer accumulation, and all-bank MAC. The declared reference services
extend this with accumulator initialization/readback, packing and transpose,
logical reductions, RMS scaling, activations, masking, and softmax.

Before execution, the simulator checks whether the whole program uses supported
semantics. Each instruction then reads its inputs, computes proposed writes, and
commits them together. A failed instruction leaves its own writes unapplied;
earlier completed instructions remain committed. Fresh state is created for each
public execution request. Optional tracing reports the regions read and written.

This is a **functional instruction simulator**, not a complete hardware state
machine. It does not simulate cycle timing, DRAM scheduling, electrical behavior,
exact BF16/F32 rounding, activation lookup-table accuracy, or a full RISC-V/CXL
runtime. The separate AiM adapter produces timing traces for a restricted subset;
a timing trace cannot validate tensor values.

## 7. Remaining work and next milestones

1. **Complete a model block.** Compose projections, positional encoding, head
   reordering/merging, output projection, attention, and feed-forward computation;
   compare the complete block against an independent implementation.
2. **Add persistent state.** Introduce a shared DRAM allocator for weights,
   scratch, and KV storage; define cache updates and repeated decode behavior.
3. **Define physical execution.** Resolve selected-register control encodings,
   result packing, precision, reduction behavior, and scalar-runtime arguments
   and completion. Reference services need verified physical translations.
4. **Extend compiler integration.** Add native device/target MLIR dialects and
   conversion passes, a maintained PyTorch-export frontend, and richer mapping
   choices as concrete consumers require them. The external mapping team owns
   analytical cost models and search.
5. **Connect serving and measure performance.** Establish GPU-prefill/CENT-decode
   worker integration, request bindings, cache ownership, and logits parity
   before claiming end-to-end serving performance.

The older structural Llama compiler remains in the repository. It can construct
validated instruction layouts, but it does not inherit the new pipeline's
numerical guarantees merely because it emits similarly named operations.

## Implementation references

- [Input operations and shape rules](../src/vllm_cent/pipeline/operations/)
- [Semantic, sharded, and device IR](../src/vllm_cent/pipeline/ir.py)
- [Mapping interface and validation](../src/vllm_cent/pipeline/mapping.py)
- [Target IR, allocation, and emission](../src/vllm_cent/pipeline/target.py)
- [Compiled artifact and binding rules](../src/vllm_cent/pipeline/artifact.py)
- [Reference matrix/normalization lowering](../src/vllm_cent/pipeline/reference_codegen.py)
- [Attention lowering](../src/vllm_cent/pipeline/attention_codegen.py)
- [Functional execution API](../src/vllm_cent/simulator/api.py)
- [Physical execution questions and source evidence](research/execution-contracts.md)
- [Compiler architecture and design rationale](MULTI_LEVEL_COMPILER.md)

This document describes the implemented interfaces as of the date above. The
shorter [project-state page](PROJECT_STATE.md) tracks ongoing changes.
