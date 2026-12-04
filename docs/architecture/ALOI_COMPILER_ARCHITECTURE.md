# Aloi compiler architecture and handoff guide

Prepared for Prof Satish • 13 November 2026

## Executive summary

Aloi now has an executable compiler path from a small PyTorch Llama model to simulated next-token scores. The model includes embeddings, two decoder layers, attention, rotary position encoding, cache updates, the feed-forward network, final normalization, and the vocabulary projection. The result is a vector of logits: one score for each possible next token. An independent PyTorch implementation checks both those scores and the updated key/value caches.

The principal result is a working separation between describing a calculation, choosing device operations, assigning physical storage, and executing instructions. The same graph can be inspected at each boundary. Placement choices are supplied through a replaceable planner and checked before code generation. This is the foundation for a future layout optimizer; an optimizer itself has not been implemented.

The executable target is explicitly a **functional reference target**. Matrix projections use existing bank MAC instructions, Global Buffer transfers, and reference packing services. Several other calculations, including modular attention, run through named software reference instructions. Those instructions operate on simulated memory and use scalar Python arithmetic; they do not call PyTorch to obtain the answer. They also do not have a claimed physical CENT encoding. Physical serializers reject them.

The current model is deliberately tiny: 1,256 untrained parameters, hidden width 8, two query heads sharing one KV head, and a vocabulary of 16 entries. This establishes the complete token-to-logits data path. It does not establish execution of a trained 70B model, hardware performance, distributed inference, or integration with vLLM.

The next architectural change is to separate static KV layout from dynamic request allocation. Today, the compiler assigns addresses to complete cache tensors and every simulator invocation reloads its inputs. The proposed serving design instead reserves fixed weight and KV storage, lets vLLM assign KV blocks to requests, and passes each request's block map to a reusable decode program. That requires persistent execution state and runtime address resolution, neither of which is implemented yet.

**How to read this guide.** Sections 1–3 establish the inputs and representations. Sections 4–7 explain the actual lowering and execution path. Sections 8–10 record decisions, the proposed KV architecture, and remaining work. Section 11 gives a code map and reproduction steps for a future contributor.

## 1 Scope and terminology

A compiler translates a description of a calculation into steps a target can execute. An intermediate representation, or IR, is a structured form of that calculation between stages. Lowering means replacing a higher-level description with a more explicit one while preserving its mathematical meaning.

In this project, PIM means processing in memory: computation associated with memory banks. PNM means processing near memory: computation beside those banks. A bank is an independently addressed part of DRAM. A Global Buffer supplies values to bank computation. Shared Buffer is the storage used to exchange and stage values near memory. An accumulator holds a running sum during a dot product.

A transformer stores keys and values from earlier tokens so a new token can attend to its history without recomputing all previous layers. This stored history is the KV cache. A decode step processes a new token using that history. Prefill, which builds the initial cache from a prompt, is outside the demonstrated path.

There are three different meanings of placement:

| Question | Representation | Example |
| --- | --- | --- |
| Which parallel rank owns which tensor elements | `TensorType.placement` | Each rank owns different output rows |
| Which kind of device unit handles a value | `TensorType.domain` | PIM or PNM |
| Which actual storage holds the value | `TensorPlacement` | Channel 0, bank 2, row 1 |

A rank is one logical participant in a parallel program. A domain is not an address. The new executable path currently supports one rank with whole tensors, even though the IR can describe tensor-parallel splitting.

## 2 What the compiler receives

The model supplies the mathematical structure. The current frontend uses PyTorch modules, with Aloi operations and layers exposing calculations such as linear transforms and RMS normalization. The importer supports a defined subset of exported operations; arbitrary PyTorch code is not automatically supported. Direct construction of the same IR in Python is also possible.

Compilation and execution use different inputs:

| Input | Purpose | Example |
| --- | --- | --- |
| Model and configuration | Define operations, dimensions, and numerical constants | Layer count, hidden width, normalization epsilon |
| Tensor annotations | Identify roles and dimension meanings | Weight versus cache; query-head axis |
| Parallel plan | Specify logical tensor distribution | Split query heads across ranks |
| Device specification | Describe capabilities and geometry | Supported GEMV dtype; banks and buffer sizes |
| Placement provider | Choose legal storage and compute resources | Baseline planner or a future optimizer |
| Runtime tensor contents | Supply the actual numbers for one execution | Weights, token IDs, positions, caches |

The target description is `DeviceSpec`. Its capabilities list supported operation classes, dtypes, and selected parameters. Its architecture describes physical sizes in bytes. Its target descriptor identifies the backend and output format. A capability declaration permits an operation during lowering; it does not by itself prove that every later backend can emit or physically execute it.

The demonstration uses `reference_device()`, an explicit FP32 reference profile. It is separate from the paper-oriented BF16 profile in `examples/cent/cent.yaml`. Conversion to the older CENT executor expresses storage in scalar lanes and burst-sized slots. Integer indices occupy numerical scalar cells in this reference execution; no mixed-width physical memory ABI is claimed.

Models can be exported with metadata-only tensors when only graph structure is needed. Numerical simulation additionally needs initialized weights and inputs. The tiny example uses deterministic random weights and does not download a trained checkpoint.

## 3 The representations and their boundaries

The working demonstration follows this path:

```text
PyTorch model and tensor annotations
  -> Semantic IR
  -> Device IR selected using capabilities
  -> PlacementPlan with physical locations and resources
  -> CentProgram plus input and output bindings
  -> Functional simulator
  -> Logits and updated caches
```

An optional tensor-parallel pass sits between Semantic IR and Device IR in the general frontend pipeline. The tiny executable demonstration uses replicated tensors on one device and does not require this pass.

### Semantic IR describes the calculation

`Value` identifies a tensor and carries its `TensorType`. `Operation` connects operand values to newly produced result values. `Function` contains arguments, ordered operations, and returned values. `Module` groups functions. These are typed Python objects; the `.aloi` text is their readable printed form, not machine code.

`TensorType` contains shape, dtype, role, axis names, parallel placement, an optional whole-tensor shape for shards, and an optional execution domain. Roles distinguish weights, activations, and KV cache. Axis names explain what dimensions mean so sharding does not depend on fragile numeric axis positions. An operation checks its inputs and infers its result types when it is constructed.

Semantic IR has no execution domain or physical address. Connections use `Value` objects; printed names make those connections readable. Each result represents one logical value. Consequently, a cache-update operation produces an updated cache value rather than silently changing the meaning of the original input. A later implementation may reuse storage only if that preserves observable behavior.

### Sharded Semantic IR describes ownership

The tensor-parallel pass changes local shapes, records distribution, and inserts reductions where required. `Replicate` means every rank holds the whole tensor. `Shard` means ranks hold different slices. `Partial` means each rank holds a contribution that must be summed with others. A partial sum is not a complete result for a smaller set of elements.

This pass does not choose DRAM banks or network routes. Distributed numerical execution and collective communication remain separate unfinished work; the new placed backend rejects sharded and partial tensors.

### Device IR selects operations and movement

Device IR uses the same graph infrastructure with device-specific operation classes. For example, `aloi.linear` can become `pim.gemv`. Tensor types now specify PIM or PNM. Explicit `device.transfer` operations connect different domains.

Data operands normally occupy the operation's domain. Selected index operands are exceptions: the position operand of `pim.cache_write` can stay in PNM because it identifies locations rather than supplying arithmetic data. Embedding IDs currently have no such exception and are transferred to PIM. These are explicit per-operation rules.

### The placed representation records physical decisions

The new path represents placed work as the Device IR function together with a `PlacementPlan`. It does not yet introduce a separate general-purpose placed-operation dialect. The plan records tensor regions, staging regions, execution order, GEMV resources, and workspace. Numeric addresses are chosen directly by the current planner; separate symbolic placement and numeric allocation remain possible future refinements.

The emitted representation is `CentProgram`: an ordered tuple of typed instructions and its hardware specification. `CentExecutable` adds a manifest of physical input/output bindings. `PlacedArtifact` retains the source request, plan, and executable so callers can inspect and reuse the complete result.

## 4 How semantic lowering works

`LowerToDevice` first asks whether each semantic operation has a directly supported device implementation. Support includes operation class, result dtype, and constraints such as whether GEMV accepts bias. If no direct implementation is supported and the semantic operation has a defined decomposition, the pass expands it into smaller operations. If neither route exists, compilation fails with a diagnostic.

Two examples explain why decomposition matters. SiLU can become a sigmoid followed by multiplication with the original input. Softmax can become a row maximum, broadcast, subtraction, exponentiation, row sum, another broadcast, and division. Subtracting the maximum avoids unnecessarily large exponentials. The example profile deliberately exposes the smaller operations so these steps remain visible in Device IR.

The pass gives function arguments default domains by role: weights and KV cache start in PIM, while activations start in PNM. It then considers supported device implementations and the transfers needed to satisfy each one's operand rules. The candidate requiring the fewest new transfers wins; a tie prefers PNM. Already-transferred copies are reused. This is a deterministic local policy, not a bandwidth, latency, or memory-capacity optimizer.

Function outputs are transferred to their role's default domain. Unsupported transfers also cause failure. This keeps layer boundaries predictable, but it does not establish a runtime loader, persistent weight residency, or an efficient whole-model transfer schedule.

Passes rebuild graphs rather than changing the original values in place. `PassManager` can verify the graph before and after each pass and save its printed form. Graph verification checks connections and whether values are available before use; operation construction and rebuilding enforce shape, type, and domain rules. Numerical tests are still necessary: a well-formed graph can encode an incorrect calculation.

## 5 How physical placement works

`compile_device(function, device, planner=...)` creates a `PlanningRequest`, asks its planner for a plan, verifies that plan, and emits instructions. A manual planner and an optimizer must satisfy the same checks as the baseline. Code generation consumes the supplied choices; an invalid plan is rejected rather than quietly replaced.

The central records are:

```python
TensorPlacement(
    value,    # The Device IR tensor
    region,   # Its stored DRAM or Shared Buffer location
    staging,  # Its Shared Buffer working location
)

PlacementPlan(
    tensors,   # Placement for every input and result
    schedule,  # Operation indices in execution order
    gemvs,     # Channel, banks, register, and tile width
    workspace, # Reusable temporary Shared Buffer region
)
```

A DRAM region specifies channel, bank, row, starting column, and scalar count. A Shared Buffer region specifies a starting slot and scalar count. Counts include final padding. For the tiny profile, a burst and Shared Buffer slot hold four FP32 scalar lanes. A three-element vector therefore reserves four lanes and initializes the extra lane to zero.

### The baseline policy

Every tensor receives a separate allocation, including results of views and copies. There is no lifetime-based storage reuse in this new path. Each PIM value is assigned a distinct DRAM row on channel zero, cycling through the banks before advancing the row. Its bound region contains only the padded tensor; the baseline does not reuse the remaining row space. Every PIM value also reserves a Shared Buffer staging area. PNM values use their Shared Buffer region directly, so their stored region and staging region are identical.

A complete PIM tensor must fit within one row. This limit applies even though the GEMV implementation processes arithmetic in tiles. Arithmetic tiling does not yet make the persistent tensor layout span multiple rows or banks. Staging for all tensors plus the shared workspace must fit in Shared Buffer.

Row zero in every bank is reserved for temporary GEMV tiles. Persistent-within-invocation values start at later rows. GEMV resources explicitly select the channel, accumulator index, and tile width. The current MAC/readback recipe requires every bank in the selected channel; a plan selecting only some banks is rejected.

### What the verifier protects

The verifier checks that every value is placed exactly once, dependencies precede their consumers, domains match storage, regions fit and are aligned, and independent live allocations do not overlap. It checks the scratch reservation, supported precision and rank placement, GEMV resources, and workspace size. Instruction construction adds another layer of hardware-bound checks.

The optimizer interface is real, but its present vocabulary is narrow. A future optimizer can supply different legal choices within these records. Expressing split tensors, replication, general address formulas, overlapping lifetimes, or asynchronous schedules will require extending the records and verifier. Those capabilities must not be inferred merely from the presence of a `Planner` interface.

## 6 A linear transform through every stage

Consider an input vector `x` with three elements and a matrix `W` with two rows of three elements. The result `y` has two elements. The semantic calculation is:

```text
y[0] = x[0]*W[0,0] + x[1]*W[0,1] + x[2]*W[0,2]
y[1] = x[0]*W[1,0] + x[1]*W[1,1] + x[2]*W[1,2]
```

Its semantic operation is `LinearOp(operands=(x, W))`, printed as `aloi.linear`. The weight role distinguishes `W` from an activation; no address appears yet.

Under the reference profile, the resulting Device IR has this shape. The notation below omits type details for readability:

```text
x       arrives in PNM
W       arrives in PIM
x_pim = device.transfer(x, to=PIM)
y_pim = pim.gemv(x_pim, W)
y     = device.transfer(y_pim, to=PNM)
return y
```

The planner gives `W`, `x_pim`, and `y_pim` DRAM locations, with staging buffers; `x` and `y` receive Shared Buffer storage. Input binding initializes the declared locations and padding. The first transfer copies the input into the destination staging region and writes the destination DRAM region.

Before GEMV, explicit reads bring the DRAM operands into their declared staging buffers. The existing matrix emitter processes one group of output rows at a time. Within each group, it walks through the input tiles while retaining the running sums:

1. Initialize the selected accumulators so no result includes a stale sum.
2. Pack the input tile, zero its unused lanes, and write it to Global Buffer.
3. Pack the corresponding weight rows into row-zero scratch across the banks. Initialize inactive banks and tail lanes as well.
4. Issue the bank MAC operation. Repeat steps 2–4 for the remaining input tiles without reinitializing the accumulators.
5. After all input tiles for this output group, read the accumulators into a temporary buffer and assemble the valid output elements in logical order. Repeat from step 1 for the next output group.
6. Write the completed PIM result to its assigned DRAM region. The final transfer reads that result into the returned PNM buffer.

Packing, accumulator initialization, and readback use explicit reference services where a complete physical encoding has not been established. The multiplication and accumulation still follow the existing simulated bank instructions. Nothing in this example obtains its result by calling the PyTorch model.

The extra DRAM-to-staging and result round trips prioritize a correct, inspectable boundary. They are not an optimized physical GEMV layout. The stored matrix can reside in one bank while temporary compute tiles use all banks. A future layout must explicitly describe both retained data and the access pattern used for computation.

## 7 Execution and numerical evidence

`PlacedArtifact.bind` checks input names and logical element counts, validates integer scalar indices, and adds required padding. Its executable manifest tells the runtime which regions to initialize and which regions to read afterward. The artifact can accept new numbers without recompiling when graph shapes and layouts stay the same.

The functional simulator models addressed DRAM, buffers, accumulators, and the supported instruction effects. It tracks initialized storage and faults on reads that lack valid input. Each instruction computes its proposed writes before those writes are committed, preventing a partially completed instruction from silently corrupting state after an error. It is not a cycle-accurate model of the complete hardware controller, DRAM timing, interconnect contention, or physical arithmetic rounding.

Matrix projections reuse the existing MAC-based lowering. Modular query–key scores, probability–value products, embedding lookup, cache updates, and several PNM calculations are named software reference instructions operating on explicitly staged values. Their names identify this distinction. Physical CENT/AiM serializers reject instructions without a verified encoding.

The cache update currently reads an original cache and produces a complete updated cache. The input remains a valid logical value. Attention receives all positions in the supplied cache; the tiny decode example therefore supplies exactly the occupied history plus the new token, with no unused tail requiring a mask. Each `execute` invocation starts with newly bound memory; model weights and cache state are not retained in a persistent session. Returning updated cache tensors is useful for checking correctness but does not implement a serving allocator.

The demonstrated model has 29 explicit numerical inputs, 51 semantic operations, 102 device operations, 131 tensor placements, and 15 GEMVs. Its emitted program has 675 instructions. These are counts for the current tiny example, not performance measurements.

The notebook's logits agree with the independent PyTorch reference to approximately `1.68e-7` maximum absolute error. All four returned cache tensors agree as well. Tests also cover contexts of one and three positions, different random weights, fresh bindings without recompilation, and preservation of caller-owned inputs. The longer-context case uses synthetic previous cache entries and exercises nonzero RoPE positions; it is not a prompt-prefill demonstration.

The repository validation run for this document discovered 774 tests, with 753 passing and 21 skipped. Skipped optional integrations are not validated by that result. The existing notebook is the compact presentation; the full-model and placement tests provide the repeatable correctness checks.

## 8 Design decisions and coexisting paths

**Model descriptions remain independent of hardware addresses.** Llama-specific composition belongs in its model/example code. Tensor mathematics belongs in Semantic IR. Hardware geometry and placement enter later. This keeps a new model from requiring edits to generic bank instruction definitions.

**Operation-specific parameters belong to their operation.** RMSNorm owns epsilon; attention owns its scale; reshape owns its output shape. The shared operation base contains graph structure rather than accumulating optional settings for unrelated operations.

**Device selection and physical placement are distinct.** A supported PIM operation does not imply a specific bank layout. `LowerToDevice` selects an implementation family, and the planner assigns resources. Geometry is checked when those assignments become concrete.

**The numerical reference contract is explicit.** The new backend requires the `cent_reference` target identifier. Software services cannot silently masquerade as paper instructions. Python-float reference math validates data flow; bit-exact FP32/BF16 behavior remains a different task.

**Inspection and validation are first-class outputs.** The artifact retains the plan and source graph, and verifies that its executable corresponds to them. Readable IR dumps and the notebook expose intermediate decisions instead of hiding them behind a final trace.

Three paths still coexist. They share infrastructure but do not have identical capabilities:

| Path | Current role | Important boundary |
| --- | --- | --- |
| New `placed.compile_device` | Executes the tiny complete model from domain-aware Device IR | Single device, reference services, fixed shapes and bounded layouts |
| Older `pipeline.compile_graph` | Executes supported Semantic IR through its earlier device graph and target commands | Shared Buffer boundaries, separate mapping policy, fused attention adaptor |
| General frontend driver and structural compiler | Export larger model-layer graphs or produce structural target traces | A graph/trace is not proof of complete numerical execution |

The general `aloi-compile` driver currently accepts one decoder-layer scope and can print imported, annotated, sharded, and device stages. The complete tiny model uses a dedicated model builder and the Python API; the CLI has not been extended into a complete-model execution command. Native MLIR support is an optional arithmetic frontend; the new device and placement stages remain Python representations.

## 9 Proposed separation of KV layout and request allocation

The proposed serving architecture keeps physical layout static where possible while making request ownership dynamic. This is a design direction, not a description of today's executable runtime.

The layout planner would reserve fixed model-weight storage and K/V pools, alongside activations, staging and scratch. A static **KV physical map** would describe where a slot's data lives across layers, heads, banks and devices. A runtime allocator integrated with vLLM would own free slots and assign them to requests. Each request would carry a changing **KV slot map** that connects its logical history blocks to those slots.

An access would conceptually resolve as follows:

```text
request and logical token block
  -> request KV slot map
  -> allocated slot ID
  -> static KV physical layout
  -> layer, K/V kind, head, token offset and component
  -> physical memory location
```

This describes two responsibilities, not a commitment to two literal table lookups. The static step might use a table, a formula, or both. The exact address-resolution mechanism and where it runs must be chosen against the target execution interface. A runtime command patcher would also need an explicit contract; it should not be mistaken for unchanged machine-code execution.

For example, with four tokens per block, token position 9 belongs to logical block 2 at offset 1. A request map `[7, 2, 11]` selects slot 11. The static layout determines where offset 1 of the requested layer's keys or values lies. Another request can use the same compiled computation with a different map.

The allocation unit must be defined before implementation. Does one slot contain paired K and V, all layers, one layer, or a subset of heads? How is each kind laid out for its different attention access pattern? A KV slot is also a different concept from a Shared Buffer slot; their code names must distinguish them.

A proposed decode interface is a loaded model handle, an input token, a request descriptor containing its block map and valid length/position, and an output buffer for logits. Weights would be loaded once. New keys and values would be written directly into the request's assigned device storage. An external prefill path could populate those slots before the first decode. vLLM would retain responsibility for scheduling and sampling.

A growing context also changes how much attention work executes. Our current commands embed fixed context dimensions. Address translation alone cannot make a fixed schedule handle arbitrary lengths. Runtime loops over valid blocks, a command-submission mechanism, or a bounded family of compiled shapes must be designed and tested.

Contiguous allocation can be an initial policy for simple workloads, but code should consume a block map even when the chosen blocks are contiguous. Otherwise a request cannot grow when the neighboring region is occupied without moving data or failing. Concurrent requests also require ownership and completion rules so a freed slot is not reused while an earlier operation still reads it. Prefix sharing, eviction, offloading and advanced load balancing are later work.

## 10 Remaining work and acceptance criteria

The following items are the material unfinished work needed to move from the current demonstration to the proposed architecture. They group related code TODOs and architectural gaps rather than treating every TODO comment as an independent project.

### Runtime ownership and persistent execution

Today the runtime reloads complete tensors per call. Introduce a loaded-model session, persistent device memory, request descriptors, allocation/free operations, and indirect cache access. Reuse the project's chosen vLLM version's block-management machinery rather than maintain a second independent owner of request memory. The exact integration points still need version-specific inspection.

**Completion check:** two requests use one compiled model, grow independently, finish, and safely reuse released slots. Repeated logits match an independent reference, and neither request sees the other's cache.

### Layouts beyond the tiny model

Whole-tensor, single-row allocations and staging for every value limit scale. Represent tensor pieces distributed across rows/banks/devices, valid padding, replication, and movement between stored and compute layouts. Add safe lifetime reuse after its correctness rules are explicit. Preserve the replaceable planner contract; the optimizer supplies choices and the verifier proves legality.

**Completion check:** a matrix and cache larger than one row execute correctly with capacity and overlap checks, without hidden address choices in emission. A later optimizer must be able to inspect and provide the same supported layout representation.

### Physical attention and scalar computation

QK and SV are mathematically different access patterns: QK reduces over head components, while SV reduces over cached positions. The V layout needed for efficient bank computation is unresolved in the device-operation source. Current reference services bypass that physical mapping question. RoPE also transfers a whole table where a selected-row gather could suffice; RMSNorm lacks a general semantic decomposition and the current PNM reference implementation does not establish its physical split.

**Completion check:** explicit layouts and complete transfer/MAC/scalar recipes compute these operations on the supported target interface. Until then, software reference services remain clearly labeled and physically unexportable.

### Hardware contracts and precision

Remaining contracts include accumulator selection and width, initialization/readback encoding, result packing, scalar routine arguments and completion, and the relationship between logical dtypes and physical bytes. Existing research notes distinguish paper evidence, original reference-code behavior, and local simulator choices. A reference constant or formula is not hardware evidence.

**Completion check:** each physical instruction or routine has a documented encoding and numerical contract, with tests covering tail values, inactive banks, accumulator continuation, and transfers. BF16 behavior is compared under an explicit rounding policy rather than assumed from FP32 agreement.

### Larger models and the general driver

The CLI exports individual layers, while the complete executable demonstration is a separate small model. Integrate complete-model construction and artifact production into the driver, load trained weights, and handle real capacity requirements. The proposed Llama 3.1 70B target is not attainable merely by increasing the tiny example's dimensions.

**Completion check:** the driver builds and executes a selected full model configuration, reports unsupported features precisely, and verifies logits against a trusted implementation using the same weights and cache history.

### Distributed and model-specific behavior

Tensor-parallel IR does not imply communication execution. All-reduce needs a complete runtime implementation and tests across ranks. Biased row-parallel linear layers need care so bias is added once after reduction. Scout's routing/expert/temperature operations and expert-parallel reductions remain unsupported by the placed executor. The fused attention form and modular attention form also have different layout and parallelism boundaries.

**Completion check:** supported multi-rank graphs produce the same values as the single-rank reference, including reductions and ownership transitions; unsupported model features fail explicitly.

### Performance and serving

Timing, concurrency, continuous batching, prefill transfer, fragmentation and load balancing come after ownership and numerical correctness. A functional instruction count is not a latency estimate. Batch execution may require distinct scratch reservations or a schedule proving that workspace reuse is safe.

**Completion check:** a persistent, correct decode path integrates with request scheduling before performance claims are made. An appropriate timing model or target measurement evaluates performance separately from the numerical simulator.

## 11 Handoff and reproduction

This guide describes the working tree inspected on 13 November 2026, including implementation additions that are not yet committed. A checkout of the current committed revision alone will not reproduce the complete demonstration; preserve or commit the accompanying source, tests and notebook together.

Start with the notebook, then trace one `LinearOp` and one cache update through the following files. Paths are relative to the repository root; `src/vllm_cent/` is abbreviated as the package root below.

| Location | Responsibility |
| --- | --- |
| `notebooks/tiny_llama_walkthrough.ipynb` | Presentation with model, IR, placements and saved outputs |
| `examples/tiny_llama/model.py` and `reference.py` | Complete tiny model, numerical bindings and independent PyTorch check |
| `frontend/importer.py` | Convert supported exported PyTorch nodes into Semantic IR |
| `ir/base.py`, `ir/types.py`, `ir/semantic/` | Graph objects, tensor descriptions and mathematical operations |
| `ir/passes/`, `ir/pass_manager.py` | Annotation, decomposition, tensor parallelism and checked pass execution |
| `device/`, `legalize/lower.py`, `ir/device/` | Device specification, capability selection and domain rules |
| `placed/planning.py` | Plan records, baseline policy and physical verification |
| `placed/emission.py`, `placed/artifact.py` | Emit instructions and bind reusable numerical executions |
| `pipeline/reference_codegen.py` | Existing tiled GEMV recipe reused by the new emitter |
| `cent/`, `runtime/`, `simulator/` | Instruction definitions, physical bindings and numerical execution |
| `tests/test_placed_llama.py` and `test_placed_validation.py` | Full-model comparison and invalid-plan rejection |
| `docs/decisions/README.md`, `docs/research/execution-contracts.md` | Accepted contracts and unresolved hardware questions |

Use Python 3.14 and install the demo extras from the repository root:

```bash
python -m pip install -e '.[demo]'
python -m unittest discover -s tests -p 'test_placed*.py'
```

Open the notebook with that environment's kernel and run all cells. The corresponding Python flow is:

```python
from examples.tiny_llama import build_demo
from vllm_cent.legalize import LowerToDevice
from vllm_cent.placed import compile_device, reference_device
from vllm_cent.runtime import CentNamedScalars

model = build_demo(seed=7, context=1)
spec = reference_device()
device_ir = LowerToDevice(spec).run_on_function(model.semantic_ir)
artifact = compile_device(device_ir, spec)
inputs = tuple(
    CentNamedScalars(name=name, values=tuple(t.reshape(-1).tolist()))
    for name, t in model.runtime_inputs.items()
)
outputs = artifact.execute(inputs)
# outputs[0]: logits; outputs[1:]: K/V caches in layer order
```

To add an operation, first define and test its mathematical/type rules. Then add its frontend mapping, device-domain rules and capability declaration, a complete executable recipe, and numerical tests. A capability entry without an executable recipe is not sufficient. For new layouts, extend plan records and verification before changing the emitter. For runtime allocation, preserve the distinction between static layout and request ownership.

For debugging, inspect the first stage where values or shapes diverge. Check operand order, head layout, dtype, padding, initialized reads, and where each result is stored. A printed instruction stream that looks plausible is not a substitute for checking numerical outputs.

## Appendix Semantic operation inventory

These 26 operations exist in Semantic IR. Existence in this table does not promise execution by every backend or target profile.

| Operation | Meaning |
| --- | --- |
| `aloi.add`, `aloi.sub` | Elementwise addition and subtraction |
| `aloi.mul`, `aloi.div` | Elementwise multiplication and division |
| `aloi.exp` | Elementwise exponential |
| `aloi.activation` | Selected ReLU, sigmoid, tanh, SiLU or GELU formula |
| `aloi.copy`, `aloi.reshape` | Preserve values; optionally reinterpret their dimensions |
| `aloi.broadcast` | Repeat values along a new final dimension |
| `aloi.embedding` | Select embedding-table rows using token IDs |
| `aloi.linear` | Input times transposed weight matrix, with optional semantic bias |
| `aloi.reduce_sum`, `aloi.reduce_max` | Combine each final-dimension row into one value |
| `aloi.rms_norm`, `aloi.softmax` | Normalize rows by RMS or convert scores to probabilities |
| `aloi.split_heads`, `aloi.merge_heads` | Separate or combine head dimensions |
| `aloi.rope` | Apply position-dependent rotations using a table |
| `aloi.kv_update` | Produce a cache with selected positions replaced |
| `aloi.gqa_qk`, `aloi.gqa_sv` | Grouped-query scores and probability-weighted values |
| `aloi.attention` | Fused attention over supplied Q/K/V and optional mask |
| `aloi.attn_temperature` | Position-dependent query scaling for Scout |
| `aloi.topk_sigmoid` | Select experts and apply sigmoid routing weights |
| `aloi.moe_experts` | Evaluate and combine expert feed-forward networks |
| `aloi.all_reduce` | Sum partial results across logical ranks |

Binary arithmetic requires equal shapes. Broadcasting is explicit. Modular attention uses batch/token/head/component ordering; the older fused attention operation uses batch/head/token/component ordering. These differences must be preserved by any conversion.
