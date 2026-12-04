# Complete explicit TODO inventory

Prepared November 4, 2026 from tracked text files at commit `a02c41e`.

[Meeting brief and prioritized questions](2026-11-04-progress.md)

For self-contained explanations of every entry, see the expanded guide in
[Word](exports/CENT_TODO_Guide.docx) or [PDF](exports/CENT_TODO_Guide.pdf).
Each entry explains the background, the unfinished work, and a concrete next step.

## How to use this appendix

This appendix includes all **91 explicit TODO starts** found in the tracked repository, including research notes and tests. It searched for `TODO(`, `TODO:`, `TODO —`, `FIXME`, `XXX`, and `HACK`; all matching entries here are TODOs. Ordinary prose mentioning TODOs, untracked personal files, Git metadata, environments, and sibling reference repositories are excluded. This is an inventory of markers, not a claim to enumerate every possible defect or missing feature.

Entries below retain the original explanation, joining comment lines for readability. Each source link is pinned to this commit so its line reference survives later edits. Repeated questions remain separate to show every affected location. The meeting brief adds important unmarked gaps, including Device IR execution, persistent allocation, and Scout device lowering.

**Interpretation matters:** TODOs in the older structural lowerers do not mean the reference pipeline cannot execute the same mathematical operation. Some older TODOs are partially superseded in newer APIs: driver registration and typed activation capabilities already exist, while their older counterparts remain separate. Research notes contain additional open questions in prose; those are synthesized in the meeting brief rather than counted as explicit markers.

## Research notes (3 entries)

### `docs/research/execution-contracts.md`

- **T001 · [line 517](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/docs/research/execution-contracts.md#L517):** **TODO — physical activation export:** obtain the AFid/mode encoding, selected MAC-latch relationship, LUT contents/range and out-of-range handling, fixed-point conversion and interpolation rounding, activation-result capacity, and `RD_AF` precision/lane/channel packing. For softmax, additionally specify max reduction, exponential approximation, division, masks, and the scalar/vector transfer sequence. Until those are supplied, explicit mathematical reference services can execute and be tested, while physical serializers reject them. Activation support alone does not implement attention, KV-cache storage, or an entire transformer model.

### `docs/research/sk-hynix-aim.md`

- **T002 · [line 280](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/docs/research/sk-hynix-aim.md#L280):** **TODO — physical latch coupling:** obtain how bias writes, MAC, result reads, and activation inputs select the same intended result on the chosen device. MRS-controlled accumulation itself is established. What remains missing is the precise per-command relationship and export encoding. Internal typed operations should retain explicit register IDs; a target adapter must preserve them or reject the export, rather than silently discard the selector.

- **T003 · [line 324](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/docs/research/sk-hynix-aim.md#L324):** **TODO — activation hardware interface:** define which MAC result is consumed, which mode/LUT row selects the function, numeric conversion/interpolation and out-of-range rules, and how `RD_AF` packs results into Shared Buffer. Existing MRS/ACTAF evidence answers the mechanism; it does not answer these exact operands and formats. These export questions do not block separately named and tested mathematical reference functions.

## Example models and target configuration (4 entries)

### `examples/cent/cent.yaml`

- **T004 · [line 46](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/examples/cent/cent.yaml#L46):** TODO(paper): Whether the PNM side has a softmax unit, or softmax must be decomposed into exp, reduce_sum and div, is not settled. softmax: [bf16]

- **T005 · [line 63](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/examples/cent/cent.yaml#L63):** TODO(paper): The paper does not state which functions PNM computes; sigmoid here is a local assumption, so a sigmoid of a PNM value need not be moved to the PIM lookup tables.

### `examples/llama4_scout/model.py`

- **T006 · [line 34](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/examples/llama4_scout/model.py#L34):** TODO(chunked attention): RoPE layers attend only within chunks of ``attention_chunk_size`` (8192) positions. With at most 8192 cached positions the chunk is the whole cache, so no mask is needed; longer contexts need a chunk mask, which the toy layer does not model, so they are rejected.

### `examples/llama_70b/model.py`

- **T007 · [line 25](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/examples/llama_70b/model.py#L25):** TODO(attention mask): A cache with unused tail positions needs a mask; the toy layer does not model one.

## Hardware types, instructions, validation, and reference services (31 entries)

### `src/vllm_cent/cent/builder.py`

- **T008 · [line 152](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/builder.py#L152):** TODO(placement): We currently copy work to channel groups starting at channel zero. We need to decide whether a program represents one block or every replica, and then represent each physical group explicitly.

- **T009 · [line 214](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/builder.py#L214):** TODO(placement): Keep matrix copies inside their block channel regions. This method currently packs copies every ``channels_per_matrix``. Other transfer helpers space copies every ``channels_per_block``. When those sizes differ, the two methods select different physical layouts.

- **T010 · [line 395](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/builder.py#L395):** TODO(ISA): Define the roles of the two banks in each pair. Neighboring banks are paired like this: - pair 0: bank 0 and bank 1 - pair 1: bank 2 and bank 3 The paper does not answer these questions: - Which bank contains each input? - Which bank reads from its neighbor? - Which bank's processing unit stores the result? The current mapping uses the order found in the reference code.

### `src/vllm_cent/cent/hardware.py`

- **T011 · [line 10](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/hardware.py#L10):** TODO(architecture): We describe DRAM, Global Buffer, and Shared Buffer capacities. We need to decide whether compilation also needs CXL topology, PNM-unit count, and instruction-buffer capacity.

- **T012 · [line 14](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/hardware.py#L14):** TODO(architecture): The paper uses BF16 and moves 16 values in one 256-bit transfer. We need to decide whether custom targets may use other formats. If they may, scalar width and slot width must become explicit hardware fields.

- **T013 · [line 18](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/hardware.py#L18):** TODO(target ABI): We only store the sigmoid AFid today. We need a typed list of supported activation functions and IDs so ApplyActivation can be validated.

### `src/vllm_cent/cent/instructions/arithmetic.py`

- **T014 · [line 153](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/arithmetic.py#L153):** TODO(target ABI): Define the activation-function IDs. AiM places AFid in CFR2 and exposes results through RD_AF, but it does not map the eight numeric modes to activation functions. The hardware spec therefore keeps the sigmoid ID explicit until that mapping has a stronger source.

- **T015 · [line 198](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/arithmetic.py#L198):** TODO(emulator ABI): Define the exact EXP calculation. We know EXP uses a tenth-order Taylor approximation. We still need its coefficients, input range, rounding, overflow, and special-value behavior.

- **T016 · [line 233](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/arithmetic.py#L233):** TODO(emulator ABI): Finish the RED output and numerical contract. CENT Figure 7(b) defines a sum of the 16 lanes in one slot; Section 4.2 puts that BF16 result in the destination's first lane. The other lanes, rounding, and overlap behavior are not specified. OPsize repeats per-slot work; a whole-vector sum needs a separate stage combining those results. See docs/research/execution-contracts.md before adding numerical semantics.

- **T017 · [line 273](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/arithmetic.py#L273):** TODO(emulator ABI): Define the exact ACC calculation. We know ACC adds matching BF16 lanes. We still need its intermediate precision, rounding, overflow, and source/destination overlap rules.

- **T018 · [line 314](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/arithmetic.py#L314):** TODO(target ABI): Define how RISCV programs are called. We need entry addresses for reciprocal, square root, and RoPE. We also need PC limits and alignment, work assignment across cores, and completion behavior.

### `src/vllm_cent/cent/instructions/data_movement.py`

- **T019 · [line 35](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/data_movement.py#L35):** TODO(paper): Decide how to represent multicast. The paper mentions multicast but gives no multicast instruction. We need to learn whether it uses BCAST_CXL or another command.

- **T020 · [line 41](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/data_movement.py#L41):** TODO(paper/runtime ABI): Define how much data SEND_CXL moves. SEND_CXL has no OPsize or byte count. We need its payload size and message boundary rules.

- **T021 · [line 76](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/data_movement.py#L76):** TODO(runtime ABI): Define how RECV_CXL chooses a pending message. We know receive blocks. We need to learn how it chooses a send and reports completion or failure when several messages are waiting.

- **T022 · [line 95](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/data_movement.py#L95):** TODO(paper/runtime ABI): Define exactly which devices BCAST_CXL targets. We know DVcount is 8 bits, but the paper also mentions a device-ID mask. We need the target order, whether it includes the sender, wrapping rules, and payload size. Validation also needs a CXL topology.

- **T023 · [line 204](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/data_movement.py#L204):** TODO(paper): Explain the Regid field in WR_ABK. WR_ABK moves Shared Buffer values to DRAM but also contains Regid. We need to learn what that register does and whether "all banks" means 16 paper banks or every bank on a custom target.

- **T024 · [line 255](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/data_movement.py#L255):** TODO(ISA): Reconcile the paper and AiM copy-instruction operands. The paper provides a row and column but no bank: COPY_BKGB CHmask OPsize RO CO AiM instead requires a bank and omits the column: COPY_BKGB OPsize CHmask BK RO Confirm how CENT chooses the bank, whether AiM's bank is an extension, and whether the real instruction can start anywhere other than column zero.

- **T025 · [line 350](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/data_movement.py#L350):** TODO(ISA): Define where RD_MAC stores results from several channels. The Shared Buffer uses 256-bit slots, and a channel has 16 banks in the paper. That does not establish the width or order of RD_MAC results. Confirm result precision, bank ordering, and the number of slots written per channel. RD_MAC provides only one Rd for several channels, so their relative slot positions also need a contract. Confirm whether WR_BIAS broadcasts one Rs or reads a different slot for each channel; see docs/research/sk-hynix-aim.md.

- **T026 · [line 360](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/data_movement.py#L360):** TODO(ISA): Define which accumulator WR_BIAS initializes. MAC_ABK and RD_MAC name a register, but WR_BIAS does not. Confirm whether it selects an implicit register, initializes every register, or uses hidden state.

- **T027 · [line 366](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/data_movement.py#L366):** TODO(runtime): Define how WR_BIAS source values enter the Shared Buffer. WR_BIAS reads Rs; it does not create a constant. Operations that start an accumulation need a slot containing zeros, but neither the paper trace nor the public AiM timing simulator defines how the runtime loads that slot.

### `src/vllm_cent/cent/instructions/validation.py`

- **T028 · [line 135](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/validation.py#L135):** TODO(address units): This API counts scalars, but AiM sources describe CO as a burst-column index. Audit and migrate addresses, builders, renderers, and tests together; see docs/research/sk-hynix-aim.md. Row wrapping and alignment also need an explicit target contract.

- **T029 · [line 164](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/validation.py#L164):** TODO(paper): We assume EXP, RED, ACC, and RISCV use equal-length Rs and Rd ranges. We need each instruction's overlap and in-place rules.

- **T030 · [line 296](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/validation.py#L296):** TODO(paper/ABI): We assume equal input and output slot counts. We need separate footprints for EXP, RED, ACC, and each RISC-V routine.

- **T031 · [line 306](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/validation.py#L306):** TODO(architecture): We incorrectly check remote Rd against the local device. We need the destination device's topology and buffer geometry.

- **T032 · [line 312](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/instructions/validation.py#L312):** TODO(architecture): We need a CXL topology to check the 8-bit DVcount and the destination buffers on every receiving device.

### `src/vllm_cent/cent/program.py`

- **T033 · [line 11](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/program.py#L11):** TODO(runtime): Instructions do not tell a loader what each address contains. We need tensor locations, initial data, inputs, and output locations. When the runtime materializes a logical vector, it must use the vector layout to write every occupied lane and explicitly zero each partition's padding lanes.

### `src/vllm_cent/cent/reference.py`

- **T034 · [line 35](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/reference.py#L35):** TODO(physical packing): The reference services below use scalar offsets and explicitly zero unused lanes. CENT describes byte-addressable RISC-V buffer access, but does not provide the routines, argument locations, or completion rules needed to translate these services. Keep physical serializers rejecting them until that target interface is defined; see execution-contracts.md.

- **T035 · [line 46](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/reference.py#L46):** TODO(physical register selection): Hynix JSSC p296 documents MRS-selected result latches. The bias-write selector bits and their scope/timing are still missing. Translate this explicit destination only after those are known.

- **T036 · [line 67](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/reference.py#L67):** TODO(physical readback): The original Python reference returns bank-order values without clearing the latch. It does not specify CENT Shared Buffer bytes. Confirm read selector, precision, channel order, and padding before translating this local packing rule into a physical RD_MAC sequence.

- **T037 · [line 165](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/reference.py#L165):** TODO(physical scalar execution): CENT assigns square root and division to RISC-V cores, but supplies no executable routine or calling convention. This service computes the formula directly; it must not emit a guessed PC value.

- **T038 · [line 331](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/cent/reference.py#L331):** TODO(RoPE on hardware): The paper and the reference CENT code do not say which steps of rotary embedding run on PIM banks, PNM units, or RISC-V cores. The older structural lowering (lowering/transformer/attention.py) emits only the element products. A physical form likely gathers the table rows of each position, multiplies with EW_MUL, and adds the signed products with ACC. This service computes the complete rotation in software instead, like ReferenceSoftmax. Replace it once the gather and pairing steps are defined.

## Older structural lowering and model compiler (33 entries)

These entries concern the older trace/structural route. Keep them separate from the numerically executable `pipeline/` implementation when reporting progress.

### `src/vllm_cent/compiler.py`

- **T039 · [line 9](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/compiler.py#L9):** TODO(frontend API): Define how model compilers are registered. An isinstance check is enough while Llama is the only supported family. A second family will need a public way to register its compiler and report what model features it supports.

### `src/vllm_cent/lowering/linear.py`

- **T040 · [line 165](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/linear.py#L165):** TODO(placement): Distinguish matrix partitions from replicated block copies. This dense channel prefix can cross from one block copy into another when a matrix uses fewer channels than ``channels_per_block``. The planner must eventually represent each copy explicitly instead of merging them into one channel mask.

- **T041 · [line 223](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/linear.py#L223):** TODO(target ABI): Encode the register selected by this restore sequence. The original functional MAC continues its selected latch across rows; Hynix JSSC p296 also documents MRS-selected accumulation latches. This older path instead reads and restores a partial sum through WR_BIAS. Its physical adapter still needs the bias-write selector and read layout. See docs/research/execution-contracts.md; the new pipeline avoids this ambiguity by keeping selected-register access explicit in reference IR.

- **T042 · [line 232](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/linear.py#L232):** TODO(dataflow): Define how RD_MAC packs results selected by CHmask. The current mapping assigns one Shared Buffer slot to each accumulator register. We still need the exact ordering of results from several banks and channels.

- **T043 · [line 238](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/linear.py#L238):** TODO(runtime): Initialize each output slot before its first WR_BIAS. Later input rows reload a real partial sum. The first input row instead needs zero, but this compiler does not yet emit or bind that value.

- **T044 · [line 243](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/linear.py#L243):** TODO(dataflow): Define unused-bank behavior and pack GEMV results. ``input_buffer`` guarantees that the last input burst is zero-padded. MAC_ABK still runs every bank in a selected channel, and RD_MAC's lane order is unknown. Keep its output as a raw span until a repacker omits unused banks and writes zero into every padding lane of the packed vector.

### `src/vllm_cent/lowering/normalization.py`

- **T045 · [line 179](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/normalization.py#L179):** TODO(sum of squares): Reduce every partial into one scalar result. MAC_ABK produces one partial sum for each active neighboring bank pair. RD_MAC exposes those values, but this function does not yet combine the pairs within one channel or combine the channels holding one vector. We first need the RD_MAC destination layout. RED sums within each slot; combining multiple slot results and handling unused output lanes still need explicit lowering and an execution contract.

- **T046 · [line 188](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/normalization.py#L188):** TODO(runtime): Initialize the first MAC values to zero. WR_BIAS reads ``partial_sum_buffer`` before RD_MAC writes any result there. The program therefore depends on that slot already containing zeros. The runtime must explicitly provide a zero-filled source slot.

- **T047 · [line 194](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/normalization.py#L194):** TODO(placement): Separate vector partitions from replicated block copies. The transfer helper repeats a block layout in every equal channel region. A final reduction must combine channels that partition one vector without also adding identical results from another block copy.

- **T048 · [line 200](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/normalization.py#L200):** TODO(dataflow): Keep unused bank pairs out of the final sum. The input binding guarantees zero padding inside every occupied partition. MAC_ABK still runs bank pairs that the layout does not use. Those pairs need zero initialization, masking, or exclusion from the later reduction.

- **T049 · [line 220](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/normalization.py#L220):** TODO(ISA): Size this span from the confirmed multi-channel RD_MAC layout. One slot is enough only if RD_MAC returns one channel or if every channel has a private Shared Buffer namespace using the same slot number.

- **T050 · [line 285](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/normalization.py#L285):** TODO(L2 norm): Produce the normalization scale from the partial sums. The instructions below calculate squared partial sums, but they do not combine results from every bank and channel or calculate a square root. The caller must currently provide the repeated scale in ``scale_buffer``.

- **T051 · [line 291](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/normalization.py#L291):** TODO(ISA): Define how unused bank groups are disabled. A layout can transfer data into fewer bank groups, but EW_MUL selects whole channels. The remaining groups still execute unless their input banks are initialized to harmless values or the hardware provides another mask.

- **T052 · [line 369](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/normalization.py#L369):** TODO(RMSNorm): Add the missing RMSNorm scale calculation. The code below produces partial sums of squares. It does not yet combine all banks and channels, divide by vector length, add epsilon, calculate the reciprocal square root, or write that scale into ``scale_buffer``.

### `src/vllm_cent/lowering/transformer/attention.py`

- **T053 · [line 474](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/transformer/attention.py#L474):** TODO(RoPE): Finish the rotary position calculation. The code below only multiplies values. A complete version must arrange Q and K into pairs, load sine and cosine for this token, and add the signed products. It is still unknown which steps run on RISC-V cores.

- **T054 · [line 480](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/transformer/attention.py#L480):** TODO(ISA): Define how unused bank groups are disabled. The transfer plan may use only part of a channel, while EW_MUL runs every bank group selected by CHmask. Results from unused groups are not read here, but they still consume work and may matter to a future stateful target.

- **T055 · [line 626](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/transformer/attention.py#L626):** TODO(placement): Define the owner of each repeated channel region. Keys are copied to every region, but values use only the first region. We do not know whether the other regions repeat this request or serve different requests.

- **T056 · [line 794](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/transformer/attention.py#L794):** TODO(attention): Assign a separate offset to each query and score. The buffers now have explicit base addresses, but every head still uses that same base. We need the exact packing of GQA heads and score rows.

- **T057 · [line 799](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/transformer/attention.py#L799):** TODO(runtime): Initialize each score accumulator with zero. WR_BIAS reads ``buffers.scores`` before the first RD_MAC writes a score. Reusing that slot after one head would initialize the next head with an old result unless the runtime supplies a separate zero source.

- **T058 · [line 805](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/transformer/attention.py#L805):** TODO(dataflow): Pack attention scores as a zero-padded logical vector. The last sequence group may not occupy every bank, and one head may not fill its final burst. MAC_ABK still executes those positions. RD_MAC must remain a raw result until a repacker copies live scores in order and writes zero to every other lane in each occupied output slot.

- **T059 · [line 1061](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/transformer/attention.py#L1061):** TODO(softmax): Add the missing softmax steps. The code below only emits two multiplications. It does not emit EXP, RED, the reciprocal calculation, or the movement between those steps. We must also decide whether to subtract the largest score before EXP. EXP changes a zero padding lane to one, so its producer must restore zero padding before the result can be treated as a logical vector or consumed by RED.

- **T060 · [line 1148](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/transformer/attention.py#L1148):** TODO(attention): Assign buffer offsets to every score row and output value. Every score row currently reads the start of the score span. A partial result is also written to the same output slot for every head and dimension. We do not know how the next row receives its prior partial or how completed output values occupy separate slots.

- **T061 · [line 1155](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/transformer/attention.py#L1155):** TODO(runtime): Initialize the first partial for each output value to zero. Later sequence rows may reload a real partial through WR_BIAS. The first sequence row has no previous partial, so its source must be a zero-filled slot rather than an arbitrary output-buffer value.

- **T062 · [line 1161](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/lowering/transformer/attention.py#L1161):** TODO(dataflow): Pack each attention output as a zero-padded logical vector. MAC_ABK operates on complete bursts across every selected bank. When the head width or sequence length does not fill them, stale values can change the dot product. RD_MAC's raw result also needs a repacker that writes each live output once and explicitly zeros every unused lane.

### `src/vllm_cent/models/llama/compiler.py`

- **T063 · [line 65](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/models/llama/compiler.py#L65):** TODO(dataflow): Repack the Q, K, and V accumulator results. RD_MAC produces one result slot per accumulator register. Attention uses burst-packed vectors instead. The paper does not define the instruction sequence or ordering that converts between those layouts. The repacker must write every occupied slot and zero every non-logical lane before the query, key, or value binding is valid.

- **T064 · [line 88](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/models/llama/compiler.py#L88):** TODO(dataflow): Repack the WO accumulator result into ``query``. The following residual addition needs a packed hidden-width vector. The paper does not define how RD_MAC results become that packed vector. The repacker must also overwrite its final padding lanes with zero.

- **T065 · [line 142](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/models/llama/compiler.py#L142):** TODO(dataflow): Repack the W2 accumulator result into ``normalized``. ACC consumes a packed vector, while RD_MAC returns accumulator slots. The required conversion is the same unresolved boundary as Q, K, and V, including the requirement to zero every padding lane.

- **T066 · [line 173](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/models/llama/compiler.py#L173):** TODO(runtime): Bind loaded model weights and request values. This compiler now names intermediate storage, but the future vLLM worker must still load actual tensors into those addresses before execution. It must pack logical vectors into complete slots and write explicit zeros in every padding lane.

### `src/vllm_cent/models/llama/feed_forward.py`

- **T067 · [line 130](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/models/llama/feed_forward.py#L130):** TODO(dataflow): Connect W1, sigmoid(W1), and W3 to this workspace. The three projections now have separate compiler bindings. This function still needs instructions that repack each RD_MAC result into the common bank-group layout used below. The paper does not define that conversion. Each repacker must write all occupied slots and zero every padding lane.

- **T068 · [line 137](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/models/llama/feed_forward.py#L137):** TODO(ISA): Define how unused bank groups are disabled. A chunk can occupy fewer groups than the selected channels contain, but EW_MUL still runs every group. The final copy must not treat an inactive group's stale bank-two value as part of the chunk.

### `src/vllm_cent/models/llama/planning.py`

- **T069 · [line 506](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/models/llama/planning.py#L506):** TODO(layout): Define when vectors are copied or split across channels. Input and FFN vectors currently repeat in each channel. Other work vectors are split across all assigned banks. This difference is not yet justified.

- **T070 · [line 548](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/models/llama/planning.py#L548):** TODO(dataflow): Resolve work areas that are allocated but never used. ``output``, ``x3``, ``ffn_vector``, and ``ffn`` have no users. Add their missing data movement or remove their allocations.

### `src/vllm_cent/models/llama/spec.py`

- **T071 · [line 9](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/models/llama/spec.py#L9):** TODO(model): Add the Llama settings needed for numerical correctness. The semantic feed-forward builder takes RMSNorm epsilon explicitly and uses SiLU. The older structural compiler still lacks that epsilon input. RoPE theta/scaling, model dtype, and optional projection biases remain unspecified.

## New IR, device description, and model driver (14 entries)

### `src/vllm_cent/device/cent.py`

- **T072 · [line 115](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/device/cent.py#L115):** TODO(accumulator width): accumulators_per_bank counts the MAC result registers of a bank, but not how many bytes each holds, so pim.acc has no size yet. Find the register width in the CENT paper or the AiM documentation before adding it.

### `src/vllm_cent/device/spec.py`

- **T073 · [line 170](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/device/spec.py#L170):** TODO(implementation kind): Whether a supported op runs on real hardware or only as a software reference service (with no physical encoding) will be declared by each emitter of the Step 4 target backend, not here. That backend should also check, when a spec is loaded, that every op listed in ``ops`` has an emitter.

### `src/vllm_cent/driver/stages.py`

- **T074 · [line 58](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/driver/stages.py#L58):** TODO(scope): Models are single decoder layers today; compiling N layers needs models that stack them.

### `src/vllm_cent/ir/device/pnm.py`

- **T075 · [line 106](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/ir/device/pnm.py#L106):** TODO(PNM softmax unit): The CENT paper describes PNM exponent units and RISC-V cores; whether a target computes a whole softmax in one PNM operation (a special function unit or a RISC-V routine) is a target property for the DeviceSpec. Until it is recorded there, a recipe must not assume this op is available.

- **T076 · [line 122](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/ir/device/pnm.py#L122):** TODO(RMSNorm on CENT): The existing CENT lowering computes the sum of squares with MAC_ABK in the banks and only the reciprocal root near memory, so a target may prefer a PIM/PNM split of this op over one PNM operation. Which one it supports is a DeviceSpec property; the split waits for the RMSNorm decomposition (see RMSNormOp).

### `src/vllm_cent/ir/device/transformer/attention.py`

- **T077 · [line 34](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/ir/device/transformer/attention.py#L34):** TODO(V cache layout): A bank sums along the rows it stores, but this step sums over cached positions. With V stored one position per row, the sum runs across rows; the ALOI reference mapping (tp_mapping.py) instead spreads V along head_dim over the banks. Which layout CENT uses, and so how this op lowers, is a mapping decision still to make.

### `src/vllm_cent/ir/device/transformer/rope.py`

- **T078 · [line 19](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/ir/device/transformer/rope.py#L19):** TODO(RoPE table rows): Each token reads only the table row of its position, yet this op takes the whole cos/sin table as an operand, so a transfer before it would move every row (131072 x 128 for Llama 3.1). A gather of the needed rows, before the transfer, is still to be designed; until then the table must already be in PNM.

### `src/vllm_cent/ir/passes/fuse_attention.py`

- **T079 · [line 9](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/ir/passes/fuse_attention.py#L9):** TODO(modular attention): This adaptor exists to reuse the pipeline's hand-written fused attention lowering. The goal is to lower the decomposed ops one by one (score GEMV, softmax, value GEMV) and let fusion be an optimization over them, not a single hand-written emitter. Remove the adaptor once the backend lowers the decomposed ops. """

- **T080 · [line 87](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/ir/passes/fuse_attention.py#L87):** TODO(attention TP): With tensor parallelism the heads are split across ranks. ReshapeOp and AttentionOp accept only whole tensors, so such chains stay decomposed until the fused form gets a placement rule.

- **T081 · [line 92](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/ir/passes/fuse_attention.py#L92):** TODO(attention layout): The IR keeps the token-first layout, KV cache [batch, context, kv_heads, width], while AttentionOp expects [batch, kv_heads, context, width]. The IR has no transpose, so this adaptor converts with reshapes only, and a reshape moves no data. That works only when kv_heads or context is 1: a Llama 70B cache at tp=1, [1, 2048, 8, 128], needs real data movement and stays decomposed. The GQA grouping itself (64 query heads over 8 KV heads) is supported by AttentionOp. Open question: lower gqa_qk / gqa_sv directly on the token-first layout (the intended fix, see the module TODO), or teach the fused lowering to read token-first caches. A per-step transpose of the whole cache is not an acceptable fix. Swapping dimensions 1 and 2 by a reshape is only valid when one is 1.

### `src/vllm_cent/ir/semantic/linalg.py`

- **T082 · [line 151](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/ir/semantic/linalg.py#L151):** TODO(row-parallel bias): A model with a biased row-parallel layer (e.g. an o_proj with bias) needs the bias added after the all_reduce. The TP pass could split such a linear into a bias-free linear and an add; it does not yet, so the combination is rejected.

### `src/vllm_cent/ir/semantic/normalization.py`

- **T083 · [line 142](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/ir/semantic/normalization.py#L142):** TODO(RMSNorm decomposition): Implement Decomposable once the IR can express mean / sqrt / eps (constants or an rms_inverse op) and the weight's broadcast over the leading dimensions.

### `src/vllm_cent/ir/semantic/transformer/attention.py`

- **T084 · [line 298](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/ir/semantic/transformer/attention.py#L298):** TODO(attention TP): Head-split q/k/v would follow the gqa ops' rule (whole head groups per rank); not needed by the backend yet.

### `src/vllm_cent/ir/semantic/transformer/moe.py`

- **T085 · [line 204](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/ir/semantic/transformer/moe.py#L204):** TODO(expert parallelism): Splitting the expert axis gives each rank whole experts, which also yields a partial sum. It needs a rank-local slice of the replicated routing weights; the IR has no such op yet.

## Executable pipeline, simulator, and tests (6 entries)

### `src/vllm_cent/pipeline/ir.py`

- **T086 · [line 351](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/pipeline/ir.py#L351):** TODO(multi-device): Target lowering accepts exactly one rank on logical device zero. Running a tensor-parallel function needs one rank graph per device plus all-reduce lowering; neither exists yet. Names come from the printer's rules, so a device graph uses the same names as the IR dump of the function it came from.

- **T087 · [line 458](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/pipeline/ir.py#L458):** TODO(linear bias): The reference GEMV lowering computes x @ W.T only. A bias needs either an addition after it or a bias-aware accumulator initialization (CENT's WR_BIAS); neither is wired up.

- **T088 · [line 473](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/pipeline/ir.py#L473):** TODO(unscaled RMSNorm): The reference RMSNorm lowering multiplies by a weight tensor. Llama 4's QK-norm has none; lowering it needs either a weightless variant of the emitter or a constant ones vector.

### `src/vllm_cent/pipeline/mapping.py`

- **T089 · [line 204](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/pipeline/mapping.py#L204):** TODO(runtime): Multi-rank IR is verified, but CXL routing and collective execution require a runtime ABI before code generation can support it.

### `src/vllm_cent/simulator/state.py`

- **T090 · [line 459](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/src/vllm_cent/simulator/state.py#L459):** TODO(simulator performance): Copying the complete buffer preserves all-or-nothing writes, but costs time proportional to its capacity even for one slot. A future storage change should copy only touched chunks while retaining the existing failed-commit and overlapping-write behavior.

### `tests/test_llama_lowering.py`

- **T091 · [line 1652](https://github.com/BhavyeMathur/vLLM-CENT/blob/a02c41e/tests/test_llama_lowering.py#L1652):** TODO(test): Add numerical end-to-end expected values after tensor bindings and executor behavior exist. Known opcodes do not prove that the Llama data flows through the program correctly.
