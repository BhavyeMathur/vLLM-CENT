# Project state

Last synchronized: 2026-11-05

## Goal

Compile a model decode step for CENT/PIM hardware. vLLM will eventually own
request scheduling and sampling; serving integration is not implemented.

## Current executable milestone

The [tiny Llama notebook](../notebooks/tiny_llama_walkthrough.ipynb) runs a complete
**two-layer, 1,256-parameter model** from token ID to 16 vocabulary logits and four
updated cache tensors:

```text
PyTorch → Semantic IR → new Device IR → checked physical placements
        → CentProgram + bindings → existing functional simulator
```

- The model includes embeddings, Q/K/V and output projections, grouped-query
  attention, RoPE, cache updates, RMSNorm, SwiGLU, residuals, final normalization,
  and the vocabulary projection. Its deterministic random weights are untrained.
- `vllm_cent.placed.compile_device` accepts new Device IR and an explicit CENT
  reference profile. A replaceable `Planner` returns a `PlacementPlan`; every
  plan is verified before emission. No layout optimizer is implemented.
- PIM values occupy actual simulated DRAM regions. PNM values occupy Shared
  Buffer. DRAM operands are explicitly staged for reference computation and
  results written back. GEMV uses existing tiled Global Buffer / bank MAC
  instructions with explicit accumulator selection and packing services.
- Embedding, modular QK/SV, cache updates, normalization and scalar operations
  use named **software reference instructions**. QK/SV do not yet lower to
  physical PIM MAC sequences. No PyTorch or NumPy calculation supplies the
  simulator's result; an independent PyTorch implementation checks it afterward.
- The notebook shows the actual model, runtime inputs, both IRs, selected
  physical placements, emitted instruction counts, logits, and cache comparisons.
  It executes from top to bottom with saved outputs.
- Full-model tests cover contexts 1 and 3, seeds 7 and 19, all cache outputs,
  nonzero rotary positions, and rebinding new weights/data without recompilation.
  The notebook's maximum logit error against PyTorch is about `1.7e-7`.

## Execution contract and limits

- This is single-device, static-shape **functional reference execution** with
  FP32 inputs and Python-float arithmetic, not hardware-accurate BF16 or timing.
  Integer IDs occupy reference scalar cells; no mixed-width physical ABI is claimed.
- The baseline planner gives every tensor separate contiguous storage. Each PIM
  tensor must fit one DRAM row; row zero in every bank is reserved for GEMV
  scratch. Every tensor has Shared Buffer storage or staging, so all staging plus
  workspace must fit. Broader layouts and safe buffer reuse remain future work.
- Weights remain in DRAM during one invocation, but each execution binds fresh
  input memory. There is no resident-model session or persistent simulator state
  across invocations. Updated caches are explicit outputs and can be rebound.
- The demonstration processes one new token. Its cache contains exactly the
  occupied history plus that token, without unused capacity requiring a mask.
  Context >1 tests use synthetic history; they do not demonstrate prompt prefill.
- Physical CENT/AiM serializers reject reference instructions. Their hardware
  encodings, precision, scalar ABI, packing and completion rules remain open;
  see [execution contracts](research/execution-contracts.md).
- Tensor-parallel sharding and all-reduce exist in IR, but the placed executable
  path rejects sharded tensors and does not execute distributed communication.
- Scout's model-specific operations, large pretrained checkpoints, dynamic
  shapes, sampling, GPU prefill, and vLLM worker integration are not demonstrated.

## Other retained paths

- The PyTorch driver exports the larger Llama/Scout example graphs and can lower
  supported graphs to capability-selected Device IR. That alone does not prove
  that a complete model is executable on a given physical device.
- The older `pipeline.compile_graph` path remains available, with its existing
  Shared Buffer mapping, attention fusion, numerical reference operations, and
  optional native MLIR arithmetic frontend.
- The older structural Llama compiler and AiM timing serializer remain available.
  Structurally valid traces do not prove numerical execution.

## Validation and next work

Current validation: 774 discovered tests, 753 passed and 21 skipped; strict mypy
passes for all 128 source modules. The presentation notebook executed successfully.
Skipped optional-toolchain/oracle tests are not evidence of those integrations.

1. Broaden the checked layout representation beyond one-row DRAM tensors and
   reduce staging/memory usage while keeping layout choices separate from emission.
2. Lower modular attention to reusable MAC/transfer recipes and establish physical
   implementations for the remaining reference services.
3. Add persistent model/cache sessions and repeated decode with valid history.
4. Validate larger trained models and supported precision before distributed
   execution, performance claims, and serving integration.
