# L40S training megakernel

The performance target is **2× compiled BF16 PyTorch throughput on average**.
Compare mean whole-step times for the same model and workload, including forward,
mean cross-entropy and all 17 matrix gradients. Both arms exclude the optimizer.
At batch 16 and context 1,024, the saved PyTorch mean of 8.079 ms gives a
4.039 ms target. Use interleaved timing windows on the same L40S to verify a
claimed speedup. [PyTorch reference](../../../runs/byte_transformer/l40s-split-stage-profile-20261205T060235Z/comparison.json).

Keep intermediates in registers or shared memory through their last on-chip
consumer. Every intermediate written and reread through global memory needs
a concrete reason that the handoff cannot stay on chip. This includes accesses
served by L2. When an activation is saved for backward, its immediate forward
consumer can still use the on-chip copy.

For dense global loads and stores, lay out each warp instruction so its
participating lanes cover complete, aligned 32-byte sectors. Check the
addresses issued by one instruction at a time. Adjacent values touched by
two scalar instructions can request the same sector twice. Use aligned
vector accesses for adjacent values already owned by one lane. Where the
MMA fragment layout requires a lane exchange, compare L2 read and write
sectors and whole-step time. Retain a partial-sector layout when its
lower execution cost wins at the target shape. Mask partial tiles for
correctness.

For kernel development at batch 16, context 1,024 and width 256, start from
`staged_loop_ln2_mlp` with wave 16. It uses **90 compute kernels**
per step and averaged **7.762 ms** for forward, loss and backward on one L40S.
The 96-kernel control averaged 7.775 ms in the same run and previously
recorded 7.706 ms. One cooperative kernel projects the 256 byte
embeddings, synchronizes its blocks, gathers by token and applies RoPE.
Each forward MLP reads its LayerNorm 2 output from shared memory and passes
rounded GELU fragments in registers from the up projection to the down projection.
All 13 backward dX matmuls pass their rounded output to LayerNorm in shared memory.
The Modal runner builds with CUTLASS 3.9.2. For a local build, set
`HUTTER_CUTLASS_INCLUDE` to the path of that release's `include` directory.
Test the strongest complete version of a candidate against this schedule
in the same run. Timing an isolated change is useful when its result will
determine what to implement next.
[Kernel counts, whole-step timings, gradient checks and traffic counters](../../../runs/byte_transformer/l40s-ln2-mlp-20261205T220811Z/comparison.json).

```python
from src.kernels.l40s import megakernel_loss_and_grads

loss, _ = megakernel_loss_and_grads(
    model, x, y, wave_size=16, execution="staged_loop_ln2_mlp"
)
```

Experimental persistent SM89 CUDA megakernel for the exact 3.23M-parameter looped
RoPE byte Transformer. It fuses forward, mean cross-entropy and matrix-gradient
backward into one cooperative kernel launch. The **original**, dynamically
scheduled implementation's [Modal L40S smoke check](../../../runs/byte_transformer/l40s-megakernel-smoke-20261205T002427Z/comparison.json)
compiled and ran the extension with the 100 MB checkpoint. All 17 matrix gradients
met tolerance on both synthetic batches, but logits exceeded the 0.5% relative
L2 limit on both. Forward parity is not established. In a separate
[L40S timing run](../../../runs/byte_transformer/l40s-megakernel-performance-20261205T004426Z/comparison.json)
at batch 16 and context 1024, compiled BF16 PyTorch took 8.46 ms for forward,
loss and backward. The fastest setting in that original run (wave 16) took 19.39 ms;
the default (wave 4) took 22.72 ms. Timings exclude compilation and optimizer updates.

## Single-GPU training schedule

The revised implementation borrows the [Qwen training megakernel's](https://github.com/kiddyboots216/training-megakernel)
matched comparison: run **the same device stages** inside a persistent launch
or as individually launched kernels captured in a CUDA graph. It does not
import Qwen code, require Hopper, or add its distributed optimizer and runtime.

For this model the schedule is fixed. Each CTA processes a grid-stride slice
of each stage's tiles; there is no global work queue to reset. Forward saves
BF16 LN1 outputs and rotated Q/K plus V for each of the six applications.
Backward reads these instead of re-running LN1 and the QKV projection. The two
visits to each shared block have separate activations but accumulate into the
same physical weight gradients. This trades workspace for less recomputation.
The optimizer still runs outside the kernel. `execution="staged"` on
`loss_and_grads` is the control; the default and the autograd path are persistent.

Compare both against compiled BF16 PyTorch on the actual training shape:

```bash
python -m src.kernels.l40s.compare_schedules \
  --checkpoint runs/byte_transformer/attn-loop5-100mb-cautious-20261204T183636Z/trained.pt \
  --wave-size 16
```

All three timed arms use CUDA graph replay, the same weights, and identical
synthetic input bytes. The report includes eager-reference errors for loss,
logits, and all 17 gradients, plus a stricter staged-vs-persistent check.
It prints timings even on a numerical mismatch and exits nonzero if parity
fails. The original timing above is **not** a timing of this revision.

The [matched wave-16 run](../../../runs/byte_transformer/l40s-fixed-schedule-20261205T012117Z/comparison.json)
on Modal L40S measured **7.94 ms** for compiled PyTorch, **16.17 ms** for the
staged graph, and **18.10 ms** for the persistent kernel (30 timed replays per
arm). Each custom arm uses 585.5 MiB of workspace. Their logits and loss
matched each other on this batch, but the worst matrix gradient differed by
0.092% relative L2 (strict same-stage limit: 0.01%). Against eager PyTorch,
both passed loss and gradient tolerances but missed the logits limit: 1.046%
relative L2 vs 0.5%. Keep compiled PyTorch for training.

## Output-owned MLP input gradient

`loss_and_grads(..., execution="staged_owner")` changes only MLP backward.
The producer computes the same two weight gradients and writes BF16 `dZ`
once. A four-warp block then owns each 64-row by 64-channel tile of
`dX = dZ @ W_up`, accumulating the entire hidden dimension in FP32 before
storing the result. This removes the input-gradient atomics, **not** the
weight-gradient atomics. All six applications reuse one `dZ` buffer (32 MiB
at wave 16). The persistent and original staged paths are unchanged.

```bash
python -m src.kernels.l40s.compare_mlp_dx \
  --checkpoint runs/byte_transformer/attn-loop5-100mb-cautious-20261204T183636Z/trained.pt
```

The isolated comparison uses block 0's actual activations and incoming
gradients on a fixed synthetic batch. It times the whole MLP backward with
atomic `dX`, the split producer plus owner `dX`, and that same producer plus
a library GEMM. A separate `dX`-only timing excludes production of `dZ`.
The default skips full-model compilation and timing. Add `--full` to include
an end-to-end CUDA graph comparison without updating weights.

The [L40S owner experiment](../../../runs/byte_transformer/l40s-owner-dx-20261205T040031Z/comparison.json)
returned results in 46 seconds from the local launch. Median complete MLP
backward was 0.961 ms (atomic), 0.459 ms (owner), or 0.390 ms (library GEMM
with the same split producer). Full staged forward/loss/backward fell from
16.44 to 13.47 ms; compiled PyTorch took 8.05 ms. Isolated tile parity passed,
but both custom full-step paths retained the 1.046% logits error.

## Attention memory traffic

The 64-query by 64-key causal forward tile keeps scores, probabilities and the
running output on chip. It writes BF16 output and FP32 row log-sum-exp; it
never allocates a sequence-by-sequence score tensor. Backward uses a different
owner: one CTA finishes a key/value tile across its causal query suffix. That
CTA can round and inverse-rotate `dK` and write K/V directly into the layout
consumed by both projection gradients. `dQ` still has multiple contributors:
it is inverse-rotated only after its FP32 atomic accumulation is complete.

At 16 x 1024, bypassing standalone BF16 `dK` and `dV` removes 16 MiB of
workspace and 32 MiB of **logical temporary reads/writes** per application.
That is not a prediction of 32 MiB fewer bytes at the GDDR6 pins: some
accesses may hit L2, and the packed stores have a different access pattern.
To compare both epilogues, including the final `dQ` pack, on an L40S:

```bash
python -m src.kernels.l40s.compare_attn_io --ncu "$(command -v ncu)"
```

The reference uses PyTorch flash attention backward and independent BF16
inverse RoPE. The timing is unprofiled CUDA graph replay; optional Nsight
Compute ranges measure warm DRAM read/write bytes in a separate execution.

In the [matched L40S run](../../../runs/byte_transformer/l40s-attention-io-20261205T041721Z/comparison.json),
direct packing took 302.7 us vs 307.2 us for the separate pass. Packed K and
V were bitwise equal on 2 x 80 and 16 x 1024. Nsight counted 46.71 MiB of
DRAM reads plus writes for the separate path vs 0.86 MiB for direct packing
inside one warm isolated replay. The latter counted zero DRAM reads. These
are not compulsory byte counts: successive replays reuse the same addresses,
and later cache writebacks and projection consumers are outside the range.
No whole-step timing or forward-logit parity check was run for this revision.

### Query-owned dQ experiment

`python -m src.kernels.l40s.compare_attn_io --query-owner` compares the entire
backward-and-pack region with direct K/V stores in both arms. The control
reuses prezeroed FP32 dQ scratch, as in training; its pack operation restores
the scratch for the next call. The experimental arm uses a K/V-only pass and
a query-owned pass. Each query tile recomputes its causal scores and score
gradients, accumulates dQ on chip, then writes inverse-rotated Q straight to
the packed output. No FP32 dQ scratch is allocated or cleared in this arm.
The test checks all three gradients against PyTorch flash attention, including
partial tiles, and requires repeatable output from the owner path. Add `--ncu`
with the profiler executable for warm DRAM counters. This comparison does not
change the training default or measure the full model.

In the [query-owner L40S test](../../../runs/byte_transformer/l40s-query-owned-dq-20261205T044127Z/comparison.json),
the complete region fell from 303.9 us to 264.6 us (12.9% less time), including
the second score sweep. Warm replay DRAM reads plus writes measured 13.12 MiB
vs 0.031 MiB; those are isolated cache-dependent counters, not full-step
traffic savings. All three shapes passed. At 16 x 1024, dQ relative L2 error
vs PyTorch flash was 0.00935%, K/V matched the atomic control bitwise, and
repeating the owner path produced the same packed gradients bitwise.

### Combined full step

`execution="staged_combined"` and `execution="persistent_combined"` use both
the MLP dX owner and the attention dQ owner on all six reverse applications.
They reuse one BF16 MLP `dZ` buffer and omit the FP32 atomic dQ scratch.
Neither changes the training default.

```bash
python -m src.kernels.l40s.compare_schedules --combined --wave-size 16 \
  --checkpoint runs/byte_transformer/attn-loop5-100mb-cautious-20261204T183636Z/trained.pt
```

The [matched 16 x 1024 L40S run](../../../runs/byte_transformer/l40s-combined-step-20261205T045123Z/comparison.json)
measured 13.61 ms staged and 15.02 ms persistent for the combined full step.
The staged MLP-only control took 13.77 ms, original staged 16.34 ms, original
persistent 18.38 ms, and compiled BF16 PyTorch 8.15 ms. All arms used 60
timed graph replays on the same checkpoint and synthetic inputs, without an
optimizer update. Combined staged beat MLP-only in all 12 timing windows.
Both combined modes used 585.5 MiB of workspace and passed the strict check
against each other. Against eager PyTorch both passed loss and all 17 gradient
tolerances at the training shape but missed the 0.5% logit threshold (1.046%).

### Split MLP and balanced causal attention

`execution="staged_split"` and `execution="persistent_split"` extend the combined
schedule. The MLP computes its up- and down-projections in separate 64-token by
64-output-channel tiles. Forward saves the biased, BF16-rounded input to GELU
per block visit. Backward reads those values directly and skips the repeated up-projection.
The intermediate GELU output reuses the gradient scratch buffer during forward.
With 16 sequences of length 1,024 in one wave, the saved tensors add 192 MiB.
The forward and both backward attention passes reverse the block assignment on
alternate grid-stride rounds to distribute long and short causal sweeps more evenly.

Use `python -m src.kernels.l40s.compare_schedules --split --checkpoint PATH --wave-size 16`
for a matched comparison of the combined and split schedules and compiled PyTorch.
The check includes all 17 matrix gradients, a partial tile across two waves,
and CUDA graph replay with masked targets.

With [fresh seed-42 weights on one L40S](../../../runs/byte_transformer/l40s-split-synthetic-20261205T055334Z/comparison.json),
the split schedule reduced staged forward/loss/backward from 13.96 to 12.05 ms
and persistent execution from 15.22 to 14.26 ms at 16 × 1,024. Compiled PyTorch
took 8.22 ms. Both split paths passed the eager-reference checks, the two-wave
partial-tile check, and the all-padding replay. The old and new staged paths
produced identical logits on the timing batch. These timings cover all three
changes together and exclude the optimizer.

### Retiled projections and LayerNorm backward

`execution="staged_retiled"` and `execution="persistent_retiled"` compute two
64-channel heads per QKV forward tile. Each visit retains its normalized BF16
MLP input for backward. The three gradient projections feeding LayerNorm
accumulate in FP32 and store BF16 at the rounding point used by the previous
schedule. Their outputs are fully overwritten, so this path skips the scratch
clears.

MLP backward applies the exact GELU derivative when writing the preactivation
gradient. The same epilogue replaces the saved preactivation with its BF16
GELU value for the down-projection weight gradient. Each weight gradient uses
its own matrix multiply. Blocks split the token reduction and a final pass
adds FP32 partial tiles in a fixed order. The partials reuse the packed
QKV-gradient workspace, which attention consumes later in the same visit.

`execution="staged_paired"` and `execution="persistent_paired"` use the same
two-head QKV tile, retained LayerNorm outputs and BF16 scratch. Their MLP
backward uses the previous fused weight-gradient producer. At batch 16 and
context 1,024, both paired and retiled schedules use 809.5 MiB of workspace,
32 MiB more than the split control.

Use `python -m src.kernels.l40s.compare_schedules --retiled --checkpoint PATH --wave-size 16`
to compare split, paired and retiled execution under both launch modes to compiled PyTorch.

In the [matched L40S comparison](../../../runs/byte_transformer/l40s-retiled-synthetic-20261205T061350Z/comparison.json)
at 16 × 1,024, staged split, paired and retiled took 12.12, 10.65 and 11.90 ms
respectively. Persistent took 14.02, 12.86 and 13.37 ms. Compiled BF16 PyTorch
took 8.18 ms. On the staged path, the paired schedule reduced normalization
from 2.29 to 1.16 ms and QKV forward from 0.81 to 0.70 ms. Separating the MLP
weight-gradient multiplies increased MLP backward from 2.59 ms in paired
execution to 3.86 ms in retiled execution. All new modes passed reference
checks for loss, logits and 17 matrix gradients with seed-42 random weights.

### MLP backward operand rings

The staged paired schedule also accepts `staged_paired_ring2`, `staged_paired_ring3`
and `staged_paired_ring4`. The fused MLP backward streams alternating 8 KiB
panels of incoming gradients and normalized inputs. Each block refills a slot
after its last reader and consumes panels in issue order.

| L40S, batch 16 × 1,024 | Fused MLP backward, six visits | Whole step | Max blocks per SM in fused backward |
|---|---:|---:|---:|
| Paired baseline | 1.960 ms | 10.910 ms | 2 |
| 2 slots | 1.794 ms | 10.752 ms | 2 |
| 3 slots | 1.811 ms | 10.755 ms | 2 |
| 4 slots | 2.758 ms | 11.626 ms | 1 |

Two and three slots beat the baseline in all 16 matched full-step timing rounds.
Four slots raised shared memory per block from 43 to 51 KiB. Loss, logits and all
17 matrix gradients passed the target-shape eager checks. All variants matched
the paired baseline across all five shapes. At batch 1 × 16, the baseline and
the three rings produced identical logits with a relative L2 difference of
0.00549 from eager, above the 0.005 threshold. The benchmark used synthetic
weights and bytes and measured forward, loss and backward. [Timings, parity and hardware counters](../../../runs/byte_transformer/l40s-mlp-operand-ring-20261205T065524Z/comparison.json)

### Dedicated operand loader

In `staged_paired_warp2` and `staged_paired_warp3`, a fifth warp copies operands.
Each of the four compute warps can acquire a ready slot independently. The
loader waits for all readers before reusing a slot, and the compute warps
synchronize when exchanging shared GELU fragments. The five-warp control
`staged_paired_park2` parks the extra warp and keeps cooperative loading.

At batch 16 × 1,024 on one L40S, the fused MLP backward took 1.825 ms for the
four-warp cooperative ring, 2.683 ms with the fifth warp parked, and 2.607 ms
with the fifth warp loading two slots. These variants used 254 registers per
thread. The four-warp kernel allowed two resident blocks per SM and the five-warp
kernels allowed one. Targeting two blocks in `staged_paired_warp2_occ2` cut the
register allocation to 168 per thread, increased local-load sectors from 30,720
to 3,317,760, and took 3.485 ms. [Five-warp measurements and parity](../../../runs/byte_transformer/l40s-mlp-warp-loader-20261205T161955Z/comparison.json)

The four-warp alternative `staged_paired_warp2_three` dedicates one warp to
loading and distributes the two weight-gradient tiles over three compute warps.
In its matched control, `staged_paired_park2_three`, those three warps load
cooperatively and the fourth parks. All arms used two operand slots.

| Warp roles per block | Fused MLP backward, six visits | Whole step | Tensor Core activity in fused backward |
|---|---:|---:|---:|
| 4 cooperative | 1.777 ms | 10.589 ms | 30.2% |
| 3 cooperative + 1 parked | 2.478 ms | 11.115 ms | 18.3% |
| 3 compute + 1 loader | 4.140 ms | 12.659 ms | 10.8% |
| 4 compute + 1 loader | 2.571 ms | 11.340 ms | 17.8% |

The three-compute-warp loader retained a device-reported limit of two blocks
per SM. It recorded 1.00 active and 0.11 eligible warps per scheduler, down
from 1.80 active and 0.30 eligible in the four-cooperative-warp kernel. All
variants matched the control on five shapes, with the previously noted eager
logit discrepancy at batch 1 × 16. [Four-warp measurements and parity](../../../runs/byte_transformer/l40s-mlp-four-warp-loader-20261205T162313Z/comparison.json)

### Readiness by 64-token group

In `staged_paired_queue64`, producer blocks write the BF16 preactivation
gradient (`dZ`) to the existing workspace. After all 32 channel bands for a
64-token group are visible, the final writer publishes the group's ID. Four
consumer blocks pick up its four 64 × 64 input-gradient tiles. The producer
and consumer blocks share a cooperative launch sized to fit on the GPU. The
matched control `staged_paired_queue64_late` adds a grid-wide barrier before
consumption. The inline variant `staged_paired_ready64` has the final writer
compute all four tiles itself. Its delayed control is `staged_paired_late64`.

On one L40S at batch 16, sequence length 1,024, and width 256, the median
times for a synthetic forward and backward pass were as follows. The MLP
column sums the producer and input-gradient region across six block visits.

| Handoff | MLP region | Full step |
| --- | ---: | ---: |
| Existing two-slot ring, separate kernels | 2.413 ms | 10.571 ms |
| Queue, wait for all groups | 3.653 ms | 11.765 ms |
| Queue, start each ready group | 3.060 ms | 11.229 ms |

Early consumption cut queue step time in all 20 paired windows (median
4.56%). The ready queue still took 6.31% longer per step than the existing
two-slot ring in the paired comparison. Both
queue launches reserved 192 producer blocks and 92 consumer blocks.
Across 24 separately instrumented visits, a median of 253 of 256 groups
finished their input gradient before the final group became ready.
[Matched timings and overlap traces](../../../runs/byte_transformer/l40s-mlp-queued-ready64-20261205T164241Z/comparison.json)
and [one visit's timeline](../../../runs/byte_transformer/l40s-mlp-queued-ready64-20261205T164241Z/queue-timeline.png).

### Merged barriers in MLP backward

The four-warp, two-slot producer now uses three block barriers per 16 tokens.
After the down-projection weight-gradient multiply, it waits for the input
panel and synchronizes once. That barrier makes the input and preactivation
gradient visible to all warps and frees the incoming-gradient slot for refill.

The double-buffered MLP input-gradient multiply now uses one block barrier per
32-channel reduction panel. The warps finish their copies, rendezvous, and
prefetch the next panel into the slot they just released. For a 64 × 64 output
tile, that gives 32 block barriers in the standalone multiply and 33 in the
ready queue, including its group-ID broadcast.

On one L40S with generated bytes and random weights at batch 16 × 1,024, the
ring producer was faster in all 12 paired regional timing rounds (median
0.91% less time), while the standalone input-gradient multiply was slower
in all 12 (median 4.41% more time). Across 24 paired full-step windows,
median time increased 0.13% for the ring and 0.08% for the ready queue. At the target
shape, old and new logits were identical and all 17 matrix gradients agreed
within a relative L2 difference of 9 × 10⁻⁸.
[Before-and-after measurements](../../../runs/byte_transformer/l40s-mlp-merged-barriers-20261205T170019Z/comparison.json)

In a separate BF16 input-gradient test, moving the copy after the wait while
retaining two barriers slowed the kernel by 2.97% on reused buffers and
3.85% on eight rotating buffers. Removing the second barrier with that later
copy changed time by another +0.23% and +0.06%, respectively. Across six
visits in the model, the revised kernel moved 3,176.5 MiB at L2 and 64.6 MiB
at GDDR6. The whole warmed step moved 3.248 GiB at GDDR6 and 36.767 GiB at
L2. Dynamic instruction counts give 47.487 GiB of shared-memory reads and
15.047 GiB of shared-memory writes for the 110 kernels.
[Timing and hardware counters](../../../runs/byte_transformer/l40s-memory-traffic-20261205T170950Z/comparison.json)
and [instruction payload by stage](../../../runs/byte_transformer/l40s-memory-traffic-20261205T170950Z/summary.json).

### Fusing the first LayerNorm with QKV

Two opt-in variants of `staged_paired_ring2` replace the first LayerNorm and
QKV launches with one kernel in each of the six forward block visits. A CUDA
block keeps 64 normalized rows in 32 KiB of shared memory and double-buffers
QKV weights in another 16 KiB. One block per token group also saves the BF16
normalized rows and FP32 normalization statistics for backward.

- `staged_paired_ring2_lnqkv` assigns the six 128-channel projections of
  each token group to six blocks. Each independently normalizes its input.
- `staged_paired_ring2_lnqkv_reuse` assigns all six projections to one
  block. It computes LayerNorm once and reads its shared tile for each projection.

On one Modal L40S with synthetic bytes and fresh weights, batch 16, sequence
length 1,024, and width 256, the median GPU times were as follows. The
LayerNorm + QKV column sums the six visits. The step includes forward and
backward and excludes the optimizer.

| Schedule | LayerNorm + QKV | Forward | Step | L2 traffic for LayerNorm + QKV |
| --- | ---: | ---: | ---: | ---: |
| Separate kernels | 0.937 ms | 4.150 ms | 10.699 ms | 2.97 GiB |
| Fused, six blocks per token group | 0.778 ms | 3.992 ms | 10.542 ms | 2.22 GiB |
| Fused, one block per token group | 0.612 ms | 3.847 ms | 10.379 ms | 1.28 GiB |

The one-block version saved a paired median of 0.311 ms per step (2.91%)
and was faster in all 24 timing windows. Its four warps normalize 16 rows
each, then reuse the shared tile across the six projections. GDDR6 traffic
for the region was about 231 MiB in both the separate and one-block versions.
Both fused variants matched the separate path's logits bit for bit across all
seven shapes and the additional non-identity LayerNorm test. The maximum
relative L2 difference across the 17 gradient tensors was below 1e-7.
All three schedules reproduced the existing 0.549% relative logit difference
against eager at batch 1 and length 16 (tolerance 0.5%).
[Timings, hardware counters, and numerical checks](../../../runs/byte_transformer/l40s-lnqkv-fusion-20261205T172741Z/comparison.json).

### Consuming dZ panels inside the block that owns dX

In `staged_paired_panel_dx`, a block owns 32 tokens and all 256 MLP input
gradient columns. It computes a 32-channel BF16 preactivation-gradient
panel, uses it from shared memory, and accumulates dX in FP32 across all
1,024 channels. It writes each final dX element once. The block also saves
dZ and GELU for the up- and down-projection weight gradients.
`staged_paired_panel_split` uses the same two weight-gradient kernels and
their reduction, with separate kernels for dZ and dX. Both schedules use
the same forward pass as `staged_paired_ring2_lnqkv_reuse`.

Median times on one L40S at batch 16, sequence length 1,024, and width
256 included all six visits, the input gradient and both weight gradients.

| MLP backward schedule | Complete MLP backward | Forward + loss + backward |
| --- | ---: | ---: |
| Existing two-slot ring and separate dX | 2.481 ms | 10.256 ms |
| Separate dZ, dX and weight-gradient kernels | 3.933 ms | 11.835 ms |
| Panel-owned dX and separate weight gradients | 3.199 ms | 11.103 ms |

Panel ownership saved a paired median of 0.725 ms per step against the
separate-kernel control. It took 0.834 ms longer than the existing ring.
The new dZ + dX operation took 1.862 ms across the six visits. Its two
weight-gradient multiplies and their reduction took another 1.33 ms.
All 17 gradients passed parity checks and the logits matched the ring
bit for bit at the benchmark shape and on a masked partial tile.
[Raw matched windows, stage timings, and numerical checks](../../../runs/byte_transformer/l40s-panel-dx-20261205T173859Z/comparison.json).

Run `modal run scripts/modal_l40s_panel_dx.py` for the three-way
comparison. The runner builds on CPU and caches the verified binary.
This cold run spent 81.1 seconds compiling on CPU, 7.1 seconds inside
the GPU function, and 1.60 seconds in its 144 timed training steps.
Elapsed client time including provisioning and transfers was 181 seconds.
Each run requests one L40S with a 120-second function timeout and zero
automatic retries. [Modal runner](../../../scripts/modal_l40s_panel_dx.py).

### Computing both weight gradients as token groups become ready

The staged megakernel has two schedules for this experiment. Both keep the
32-token dZ + dX producer and use one CUDA kernel to accumulate both weight
gradients. Each consumer tile covers the same expansion and model channels
in both matrices. For each token group it accumulates `dZᵀ X` for the up
projection and `dYᵀ GELU(Z)` for the down projection.

`staged_paired_dw_ready` runs the consumer on a second CUDA stream and
publishes each token group as soon as its dZ and GELU values are available.
`staged_paired_dw_late` starts the same consumer after the producer finishes.
Both streams rejoin during MLP backward. Elapsed region timing includes
the handoff and counts concurrent execution once.

At batch 16, sequence length 1,024, and width 256 on an L40S, the median
GPU times across all six visits were:

| MLP backward schedule | MLP backward | Full model backward | Forward + loss + backward |
| --- | ---: | ---: | ---: |
| Best two-slot ring | 2.461 ms | 6.457 ms | 10.281 ms |
| Panel-owned dX, separate weight gradients | 3.187 ms | 7.287 ms | 11.047 ms |
| Dual weight gradients, delayed | 4.170 ms | 8.223 ms | 12.066 ms |
| Dual weight gradients, start as groups are ready | 3.219 ms | 7.274 ms | 11.126 ms |

Early consumption saved a paired median of 0.932 ms per step versus delayed
consumption and took 0.870 ms longer than the best two-slot ring. It split
the 12 timing windows evenly with the previous panel-owned dX schedule.
At the timing shape the producer launched 189 blocks and the consumer 64.
In all 18 instrumented visits, a sampled weight tile completed useful work
before the final group was published. The median was 267 of 512 groups
with early work. Every task finished without invoking recovery. The guarded
recovery launch is included in the timings and was also tested with forced
deferrals on masked inputs. All 17 matrix gradients passed.

`modal run scripts/modal_l40s_panel_dx.py --ready-dw` runs the four-arm
comparison. The 144 timed steps took 1.60 seconds, and the single GPU
function took 6.76 seconds. A source edit during the first CPU build caused
a manifest mismatch, bringing CPU build time to 150.3 seconds over two
attempts. The saved GPU events were parsed locally to account for CUPTI
labeling the readiness flag clear as a kernel.
[Timings, trace, parity, and attempt metadata](../../../runs/byte_transformer/l40s-dual-dw-20261205T175242Z/comparison.json).

### Sharing forward weight tiles across loop visits

At batch 16, the staggered schedule divides the batch into two groups of
eight complete sequences. Group A runs ahead through physical blocks 1 and
2. It then makes its second visit to block 1 while group B makes its first
visit there. The groups visit block 2 together in the same way, then group B
finishes its second visits. Every sequence follows the original block order
`0, 1, 2, 1, 2, 3`. The backward pass consumes all 16 sequences together.

In each paired attention output, MLP up, and MLP down projection, a CUDA
block loads a weight panel once and applies it to 64 rows from each group.
At sequence length 1,024 this halves the explicit weight copies for these
six projection launches from 576 MiB to 288 MiB. This counts bytes requested
by the global-to-shared copy instructions. Some requests can hit L2, so
off-chip traffic requires a separate measurement. QKV uses the existing
fused LayerNorm and projection kernel.

The four schedules ran in counterbalanced order on one L40S, using the
same synthetic inputs and weights. The whole step includes forward, loss,
and backward, with the optimizer excluded. The projection column sums
the six affected kernel durations from a separate trace. The last column
is the median percentage change within matched timing windows.

| Schedule | Six projections | Whole step | Step time vs. incumbent |
| --- | ---: | ---: | ---: |
| Incumbent | 0.738 ms | 10.276 ms | — |
| Staggered, separate weight loads | 0.743 ms | 10.456 ms | +1.82% |
| Staggered, shared weight tiles | 0.520 ms | 10.230 ms | −0.51% |
| Original visit order, shared weight tiles | 0.518 ms | 10.057 ms | −2.20% |

Staggering raises the number of transformer-block forward launches from
36 to 48 as the leading group starts and the trailing group finishes.
With separate loads, the schedule took 0.187 ms longer per step in the
paired-window comparison. Tile sharing recovered 0.208 ms in that schedule.
The same-visit control applied the identical shared kernel on the first
visits to blocks 1 and 2 without the extra launches. It beat the incumbent
and the staggered shared schedule in all 12 windows. CUDA reported a limit
of two resident blocks per SM for all three projections in every version.

The full-shape logits matched the incumbent bit for bit for all three
alternatives, with relative L2 errors below 8.5e-8 for all 17 gradients.
The masked two-wave test and changed-target CUDA graph replays also passed.
`modal run scripts/modal_l40s_panel_dx.py --stagger` ran 144 timed steps
in 1.48 seconds, with 6.30 seconds in the GPU function and 72.75 seconds
in the CPU build. [Timing windows, trace and numerical checks](../../../runs/byte_transformer/l40s-stagger-20261205T180954Z/comparison.json).

### Sharing forward weight tiles on all six visits

The two-visit version above matched the amount of work eligible for
cross-visit reuse in the staggering experiment. The same-visit tile only
needs two groups of rows from the same projection. Every visit supplies
those rows, including the unlooped first and last blocks.
`staged_loop_all_visits_shared` uses this tile for the attention output and
both MLP projections on every visit, covering 18 forward matrix multiplies.
The final down projection writes the residual to the input of the output head.

In the matched batch-16, length-1,024 L40S run, median step time was
10.441 ms with the original projection tile, 10.202 ms with sharing on
two visits, and 9.732 ms with sharing on all six. The all-visit schedule
won all 12 timing windows against each control, cutting paired step time
by 4.61% from the two-visit version and by 6.80% from the original.
The trace put the 18 projections at 2.254, 2.023 and 1.584 ms respectively.
At full shape the all-visit logits matched the original bit for bit and
the largest relative L2 error among the 17 weight gradients was 8.44e-8
or less. The masked two-wave and changed-target replay checks passed.
`modal run scripts/modal_l40s_panel_dx.py --all-visits` ran the 144 timed
steps in 1.46 seconds and spent 6.27 seconds in the GPU function.
[Benchmark results and timings per visit](../../../runs/byte_transformer/l40s-all-visits-20261205T181526Z/comparison.json).

### CUTLASS input gradients on the ready queue

`staged_loop_all_visits_queue64_cutlass` retains the all-six shared forward
and the existing two-slot MLP producer. When all 1,024 channels of `dZ`
are ready for 64 token rows, the producer publishes the group ID. Consumer
blocks take the group's four 64-column output tiles. Each block invokes the
CUTLASS thread-block GEMM inside the already running cooperative kernel,
accumulates over all 1,024 channels in FP32, and writes its BF16 `dX` tile.

`modal run scripts/modal_l40s_panel_dx.py --cutlass-dx` compares this
consumer with the handwritten consumer and the all-six schedule with a
separate input-gradient kernel. The CPU build fetches checksum-pinned
CUTLASS 3.9.2. Separate instrumented replays record when each group's last
output tile finishes relative to publication of the final input group.

At batch 16 and context 1,024 on an L40S, all three schedules used the
same width-256 model, synthetic inputs and CUDA graph timing protocol.

| Schedule | Complete MLP backward, six visits | Forward, loss and backward |
| --- | ---: | ---: |
| All-six forward, separate input gradient | 2.494 ms | 9.860 ms |
| Ready queue, handwritten GEMM | 3.157 ms | 10.522 ms |
| Ready queue, CUTLASS GEMM | 3.071 ms | 10.524 ms |

Both queues ran 192 producer blocks and 92 consumer blocks. In the
instrumented CUTLASS replay, the median group started its first output
tile 0.96 µs after publication (median of six visit medians). A median
252 of 256 groups finished all four output tiles before the final group
was published. CUTLASS shortened the profiled MLP region relative to the
handwritten queue, but won only seven of 12 whole-step windows against
it. The separate-input-gradient schedule beat CUTLASS in all 12 windows
with a paired median advantage of 0.654 ms.

Full-shape logits matched the incumbent bit for bit, and all 17 matrix
gradients had relative L2 error below 8.7e-8 against it. The masked
two-wave and changed-target graph replay checks also passed. The CPU
build took 89.76 seconds and the GPU function took 7.02 seconds,
including 1.48 seconds for 144 timed steps.
[Timing windows, queue timestamps and correctness](../../../runs/byte_transformer/l40s-cutlass-dx-20261205T183355Z/comparison.json).

### Standalone 128×128 input-gradient tiles

`modal run scripts/modal_l40s_panel_dx.py --wide-dx` tests a larger output
tile for `dX = dZ @ W_up`. All three schedules run the same six shared
forward visits and the same two-slot MLP backward producer. Each starts
its input-gradient kernel after the full `dZ` matrix is ready.

At batch 16 and context 1,024, the output has 16,384 rows and 256 columns.
The handwritten kernel divides it into 1,024 tiles of 64×64. The standalone
CUTLASS versions launch one block per output tile, giving 1,024 blocks at
64×64 and 256 at 128×128. Both accumulate over all 1,024 channels in FP32
and write BF16 gradients.

| Standalone dX kernel | dX, six visits | MLP backward, six visits | Forward, loss and backward |
| --- | ---: | ---: | ---: |
| Previous best, handwritten 64×64 | 0.708 ms | 2.559 ms | 9.788 ms |
| CUTLASS 64×64 | 0.379 ms | 2.218 ms | 9.498 ms |
| CUTLASS 128×128 | 0.219 ms | 2.065 ms | 9.304 ms |

The 128×128 schedule beat both alternatives in all 12 matched whole-step
windows. The paired median reduction was 4.92% versus the previous best
and 2.00% versus CUTLASS 64×64. The producer took 1.84–1.85 ms across
the six visits in all three schedules. The wider kernel used 224 registers
per thread and 48 KiB shared memory per block, with a device-reported
limit of two resident blocks per SM. Full-shape logits matched the previous
best bit for bit. The largest relative L2 difference among the 17 matrix
gradients was 8.49e-8. Masked partial tiles and changed-target graph replays
passed. The GPU function took 6.18 seconds, including 1.37 seconds for 144
timed steps. [Raw timings and parity checks](../../../runs/byte_transformer/l40s-wide-dx-20261205T190231Z/comparison.json).

### 128×128 QKV gradients, forward projections and MLP weight gradients

Run `modal run scripts/modal_l40s_panel_dx.py --wide-matrices` for the six-schedule
comparison. Each arm retains the 128×128 MLP input-gradient kernel and runs all
six visits at batch 16, context 1,024 and width 256. The QKV input-gradient
kernel reduces over 768 channels. The three forward projections retain their
fused bias, GELU or residual operations. The split weight-gradient variant
forms `dZ` and GELU first. A single launch computes both weight matrices with
eight token splits, then a separate kernel sums the FP32 partials.

| Change from the MLP dX baseline | Forward + loss + backward | Paired step time change |
| --- | ---: | ---: |
| Baseline | 9.273 ms | — |
| QKV input gradient | 8.870 ms | −4.04% |
| Three forward projections | 9.651 ms | +3.87% |
| Split MLP weight gradients | 10.063 ms | +8.60% |
| QKV input gradient and three forward projections | 9.295 ms | +0.39% |
| All three changes | 10.102 ms | +8.87% |

Across six visits QKV input-gradient time fell from 0.524 to 0.174 ms. Widening
all forward projections raised MLP up from 0.714 to 1.089 ms and MLP down from
0.582 to 0.603 ms. Attention output fell from 0.311 to 0.298 ms in that arm.
The split backward spent 1.921 ms forming `dZ` and GELU, 0.478 ms computing
both weight matrices, and 0.062 ms summing their partials. The incumbent fused
producer formed `dZ` and accumulated both weight gradients in 1.754 ms.
Full-shape logits matched bit for bit across all arms. All 17 matrix gradients,
masked partial tiles and changed-target replays passed. The GPU function took
7.78 seconds, including 1.38 seconds for the 144 timed replays.
[Measured stages, timing windows and parity](../../../runs/byte_transformer/l40s-wide-matrices-20261205T193013Z/comparison.json).

### Split MLP weight gradients with a 128×128 dZ producer

Run `modal run scripts/modal_l40s_panel_dx.py --wide-producer` to compare
the previous QKV dX winner with a 128×128 attention output projection, a
128×128 producer for the split weight gradients, and their combination.
The producer multiplies the incoming MLP gradient by the down-projection
weight, rounds the result to BF16 in shared memory, and writes both the GELU
activation and its preactivation gradient in 16-byte chunks. All four schedules
keep the original forward MLP tiles.

| Change from the QKV dX winner | Full MLP backward, six visits | Forward + loss + backward | Paired step time change |
| --- | ---: | ---: | ---: |
| Control | 2.018 ms | 9.012 ms | — |
| Wide attention output | 2.016 ms | 8.949 ms | −0.49% |
| Wide dZ + split weight gradients | 1.715 ms | 8.701 ms | −3.48% |
| Both | 1.726 ms | 8.701 ms | −3.56% |

Both split schedules beat the control in all 12 windows. On the combined
schedule, the new producer took 0.926 ms, both weight-gradient multiplies took
0.488 ms, and their reduction took 0.065 ms. Adding wide attention output
to the optimized split schedule won seven of 12 windows, with a paired median
saving of 0.007 ms. The two split schedules are effectively tied here.
All candidates matched the control's full-shape logits bit for bit, and their
17 matrix gradients passed against both the control and eager reference.
The masked tail and changed-target graph replays passed. The GPU function
took 6.30 seconds, including 1.27 seconds for 144 timed graph replays.
[Timing windows and numerical checks](../../../runs/byte_transformer/l40s-wide-producer-20261205T193349Z/comparison.json).

### Forward MLP with an on-chip GELU handoff

Run `modal run scripts/modal_l40s_panel_dx.py --onchip-mlp` to compare the
previous fastest schedule with three fused tile sizes. The fusion replaces
the two MLP forward kernels with one on each of the six visits. Each block
owns its token rows and all 256 output channels. It streams through the
1,024 hidden channels in panels of 32, saves the rounded BF16 preactivation
for backward, applies exact GELU, and immediately consumes its BF16 result
in the down projection. The residual is added after the final FP32 sum is
rounded with bias. The 32-row kernel exchanges GELU through shared memory.
The 64- and 128-row kernels pass it within each warp through registers.

| Token rows per block | Threads per block | Mean MLP forward, six visits | Mean whole step | Change in mean step |
| --- | ---: | ---: | ---: | ---: |
| Separate up and down (control) | 128 | 1.285 ms | 8.758 ms | — |
| 32 | 128 | 1.220 ms | 8.700 ms | −0.66% |
| 64 | 128 | 1.377 ms | 8.885 ms | +1.46% |
| 128 | 256 | 1.076 ms | 8.584 ms | −1.99% |

The largest tile won all 12 counterbalanced whole-step timing windows. It
used 96 KiB of shared memory and 238 registers per thread in the benchmarked
binary. Its only local-memory instructions initialize and index the 24-byte
logical-visit-to-physical-block lookup at kernel entry. The GELU handoff
has no local-memory spills. Eliminating one 32 MiB global write and at least one 32 MiB global
read per visit removes at least 384 MiB of logical GELU traffic. Physical
GDDR traffic was unmeasured. Full-shape logits matched the control bit for
bit, and the largest relative L2 difference among its 17 weight gradients
was 8.63e-8. A masked two-wave tail and changed-target graph replays passed.
The CPU build took 107.4 seconds. The one L40S function took 6.27 seconds,
including 1.26 seconds for 144 timed synthetic steps without the optimizer.
[Kernel](csrc/chained_mlp_stages.cuh) · [Matched timings and parity checks](../../../runs/byte_transformer/l40s-onchip-mlp-20261205T201511Z/comparison.json).

#### Cache residency in the 128-token forward MLP

`modal run scripts/modal_l40s_panel_dx.py --onchip-counters` profiles the six
forward MLP nodes in one warmed full-step graph. Nsight Compute uses application
replay with cache flushing disabled. The verified binary matches the timing run.
All six visits read between 1.37 and 1.40 MiB from GDDR6, including the second
visits to physical layers 1 and 2. These counters cover all tensors together.

| Measured across six visits | Result |
| --- | ---: |
| Summed kernel duration | 1.0785 ms |
| GDDR6 reads / writes | 8.29 / 372.95 MiB |
| GDDR6 bandwidth | 371 GB/s (43% of peak) |
| L2 read / write sectors, expressed in bytes | 1,016.40 / 580.00 MiB |
| L2 read sectors hitting, weighted by read lookups | 99.38% |
| Tensor Core active cycles | 28.6% |
| Active / eligible warps per scheduler | 1.97 / 0.34 |
| Shared load bank conflicts / load wavefronts | 4 / 62,914,564 |

Long-scoreboard stalls led at 2.88 warp stall cycles per issued instruction.
Math-pipe throttling followed at 1.30 and fixed-latency dependencies at 1.13.
The load dependencies can include L2 hits. GDDR6 writes during a node can
include dirty lines evicted from earlier stages.

The kernel writes 288 MiB of preactivations and residual outputs. Its lane
layout predicts 576 MiB of L2 write sectors since each store instruction fills
half of a 32-byte sector. The counter job occupied one GPU function for 42.52 seconds.
[Raw counters and per-visit records](../../../runs/byte_transformer/l40s-onchip-counters-20261205T203238Z/comparison.json).

#### Full-sector MLP loads and stores

Run `modal run scripts/modal_l40s_panel_dx.py --full-sectors` for the paired benchmark.
The new 128-row kernel loads the FP32 biases and residuals in adjacent pairs and
writes the residual output in the same pairs. For the BF16 preactivation save,
one warp shuffle exchanges packed values between neighboring row groups. Eight
lanes then write all 32 bytes of one sector in a single instruction. GELU still
feeds the down projection from registers. A contiguous bias view starting at an
odd float offset uses the scalar schedule to preserve alignment.

| Six visits, batch 16 × 1,024 | Previous fused kernel | Full sectors |
| --- | ---: | ---: |
| Mean forward MLP time | 1.041 ms | 0.963 ms |
| Mean whole-step time | 8.277 ms | 8.202 ms |
| L2 read sectors, expressed in bytes | 1,016.4 MiB | 918.9 MiB |
| L2 write sectors, expressed in bytes | 580.0 MiB | 292.7 MiB |
| GDDR6 reads / writes | 8.3 / 372.9 MiB | 8.2 / 366.3 MiB |

Both times come from the same L40S run. Full sectors cut forward MLP time
7.5% and whole-step time 0.91%, winning 11 of 12 paired timing windows.
Each kernel uses 238 registers per thread and 96 KiB of shared memory per
block. The previous kernel's traffic comes from the preceding warmed graph
profile above. Full-shape and masked-tail logits matched bit for bit. All
17 gradient checks passed. This measurement used 12.67 GPU function seconds,
including 144 timed steps and a seven-counter profile of the new kernel.
[Matched timings, numerical checks and new counters](../../../runs/byte_transformer/l40s-onchip-full-sectors-20261205T204207Z/comparison.json).

#### Full sectors in embedding, LayerNorm2 and attention output

`modal run scripts/modal_l40s_panel_dx.py --dense-full-sectors` compares the
three changes together against `staged_loop_onchip_mlp128_full_sectors`.
Embedding lanes copy neighboring 16-byte chunks. For LayerNorm2, two lanes
load contiguous sectors and exchange four words so each lane receives its
original eight FP32 values in their original order. The per-lane mean and
variance accumulation and the XOR warp reductions keep their original order.
The wide attention output projection loads and stores each residual pair as
one 64-bit value. All six forward MLP visits and the backward schedule are
shared between the two arms.

| Stage per training step | Previous time | New time | Previous L2 traffic | New L2 traffic |
| --- | ---: | ---: | ---: | ---: |
| Embedding, once | 72.8 µs | 9.4 µs | 256.7 MiB | 32.7 MiB |
| LayerNorm2, six visits | 184.0 µs | 67.5 µs | 824.5 MiB | 152.4 MiB |
| Attention output + residual, six visits | 286.6 µs | 140.6 µs | 584.2 MiB | 391.5 MiB |
| Whole forward, loss and backward | 8.481 ms | 8.156 ms | 20.698 GiB | 19.638 GiB |

Mean step time fell 3.83% over 144 timed replays. The candidate won all
12 paired timing windows. The control had averaged 8.202 ms in the preceding
Modal job and 8.481 ms in this job (8.487 ms median). The GPU graphics clock
sampled after timing was 2,325 MHz in the preceding job and 2,190 MHz here.
These are endpoint samples. The 3.83% figure uses only timings from this job.
Nsight collected the L2 byte counter separately
for each target node and each complete warmed step. Whole-step L2 traffic
fell 5.12% while GDDR6 traffic measured 3.223 and 3.222 GiB per step.
The full-shape and masked-tail logits matched the control bit for bit.
Across the 17 matrix gradients the largest full-shape relative L2 difference
was 8.81e-8. The single L40S function ran for 19.47 seconds including the
counter passes.
[Raw paired timing, parity, per-stage and whole-step counters](../../../runs/byte_transformer/l40s-dense-full-sectors-20261205T205206Z/comparison.json).

#### Full sectors in FlashAttention, LayerNorm1, matrix gradients and the LM head

`modal run scripts/modal_l40s_panel_dx.py --attention-full-sectors` compares
the patched schedule to `staged_loop_dense_full_sectors` on synthetic inputs.
The table sums each group of stages over one batch-16, length-1,024 step.
Traffic counts 32 bytes per requested sector at the indicated cache interface.
Stage times come from a separate trace of the warmed graphs.

| Stages | Counter | Previous → patched | Mean stage time |
| --- | --- | ---: | ---: |
| FlashAttention forward and both backward kernels | Issued global stores, including LSE | 385.5 → 193.5 MiB | 2.055 → 2.008 ms |
| Fused LayerNorm1 and QKV | Issued global loads | 1,266 → 1,086 MiB | 0.612 → 0.612 ms |
| QKV, output projection and head weight gradients | L2 atomic reduction sectors | 128 → 64 MiB | 0.735 → 0.691 ms |
| LM head and head input gradient | Issued global stores | 41 → 25 MiB | 0.146 → 0.141 ms |

The patch won all 12 interleaved timing windows. Mean whole-step time fell
from 8.058 to 7.952 ms (1.32%) over 144 timed replays. L2 traffic fell from
19.636 to 19.148 GiB per step. GDDR6 traffic was 3.217 and 3.214 GiB.
The full-shape and masked short-sequence logits matched the control bit for
bit. The largest full-shape relative L2 difference across the 17 gradients
was 8.89e-8. The single L40S function took 50.55 seconds including profiling.
[Timing samples, numerical checks and Nsight counters](../../../runs/byte_transformer/l40s-attention-full-sectors-20261205T210916Z/comparison.json).

#### Packed LayerNorm, QKV, RoPE and output-projection backward

`modal run scripts/modal_l40s_panel_dx.py --packed-norm-rope` compares
`staged_loop_packed_norm_rope` with `staged_loop_attention_full_sectors`.
The candidate packs the FP32 accesses in all 13 backward normalizations,
including the final head, and groups the per-row mean and reciprocal standard deviation.
It also packs QKV stores, bias and RoPE reads, saved attention output reads and
gradient writes, final head normalization reads, and optional logits writes.
The timed graphs skip the optional logits. Parity checks exercise them.

| Stages per step | Issued global load and store sectors, MiB | Mean stage time, ms |
| --- | ---: | ---: |
| Fused LayerNorm 1, QKV and forward RoPE | 1,428 → 1,078 | 0.621 → 0.516 |
| LayerNorm 2 forward | 163 → 158 | 0.068 → 0.068 |
| Final head forward and loss | 355 → 226 | 0.111 → 0.093 |
| All 13 LayerNorm backward calls | 1,544 → 824 | 0.831 → 0.834 |
| Attention output projection backward | 818 → 626 | 0.353 → 0.347 |
| FlashAttention backward including inverse RoPE | 2,837 → 2,645 | 1.510 → 1.538 |

Mean step time fell from 7.917 to 7.844 ms, a 0.91% reduction. The candidate won
all 12 interleaved windows. Whole-step issued load/store sectors fell from
16.243 to 14.692 GiB, L2 traffic fell from 19.151 to 18.216 GiB, and GDDR6
traffic rose from 3.219 to 3.229 GiB. The full and masked shapes produced
bitwise-identical logits versus the control. All 17 gradient checks passed,
including the short-sequence case with unaligned RoPE tables, QKV bias and
LayerNorm parameters. The L40S function took 23.16 seconds including timing
and both counter passes.
[Paired time samples, parity and traffic counters](../../../runs/byte_transformer/l40s-packed-norm-rope-20261205T212236Z/comparison.json).

#### Fuse dX matmuls with LayerNorm backward

`modal run scripts/modal_l40s_panel_dx.py --fused-dx-norm` compares the
packed schedule with `staged_loop_fused_dx_norm`. Each fused block computes
64 complete 256-feature rows of dX, rounds to BF16 in shared memory, and runs
the packed LayerNorm backward reduction in the same order. At batch 16 and
context 1,024, this eliminates an 8 MiB global store and read per visit.
Across six MLP visits, six QKV visits and the head, that removes 104 MiB
in each direction and the shared 8 MiB global scratch allocation.

| Per step | Packed | Fused |
| --- | ---: | ---: |
| Whole-step mean, ms | 7.738 | 7.657 |
| Time in dX and LayerNorm kernels, ms | 1.295 | 1.221 |
| GDDR traffic in dX and LayerNorm kernels, MiB | 762.4 | 690.3 |
| Whole-step GDDR reads, MiB | 1,092.2 | 1,077.7 |
| Whole-step GDDR writes, MiB | 2,216.0 | 2,095.2 |
| Whole-step L2 traffic, MiB | 18,650.5 | 18,702.9 |

Fusion won all 12 interleaved windows and reduced mean step time by 1.04%.
The previous 7.844 ms result was a separate run. On this L40S the packed
LayerNorm kernels alone incurred 637.4 MiB of GDDR traffic. Physical counters
cover all tensors accessed by a kernel, including the saved activations and
residual gradients. Across the whole graph GDDR traffic fell 135.3 MiB (4.09%).
The full-shape logits matched bitwise and the largest relative L2 difference
across the 17 gradients was 9.09e-8. Masked, unaligned, and changed-target
checks also passed. The GPU function took 22.4 seconds including both counter
passes. [Paired timings, parity checks and Nsight counters](../../../runs/byte_transformer/l40s-fused-dx-norm-20261205T213454Z/comparison.json).

#### First-visit QKV lookup by byte

`modal run scripts/modal_l40s_panel_dx.py --byte-qkv` compares the byte table
with the fused dX schedule. After the weights are packed on each step, the first
visit computes pre-RoPE QKV for all 256 embedding rows. Each token gathers its
row and applies position-dependent RoPE. The first attention residual and first
LayerNorm backward read the original FP32 embedding by byte ID. The 16 MiB
expanded embedding allocation disappears. The table, normalized rows and
statistics take 514 KiB, a net workspace saving of 15.50 MiB at this shape.

| Batch 16, context 1,024, width 256 | Fused dX | Byte QKV |
| --- | ---: | ---: |
| Mean whole step, ms | 7.680 | 7.664 |
| First embedding through rotated QKV, µs | 86.9 | 44.8 |
| First attention output projection and residual, µs | 22.9 | 28.0 |
| First visit's QKV input gradient and LayerNorm backward, µs | 93.2 | 63.3 |
| Whole-step GDDR reads, MiB | 1,076.6 | 1,062.5 |
| Whole-step GDDR writes, MiB | 2,093.3 | 2,074.2 |
| Whole-step L2 traffic, MiB | 18,703.2 | 18,580.5 |

The byte table won 11 of 12 interleaved windows and reduced mean step time by
0.21%. GDDR traffic fell 33.3 MiB (1.05%). The full-shape logits matched bitwise
and the maximum relative L2 error across 17 gradients was 9.05e-8. The masked,
two-wave case and the replay with changed bytes, targets, embedding weights and
first QKV weights also passed. The L40S function took 21.0 seconds including
the counter passes. [Paired timings, gradient checks and Nsight counters](../../../runs/byte_transformer/l40s-byte-qkv-20261205T215052Z/comparison.json).

#### Byte-table construction and gather in one launch

`modal run scripts/modal_l40s_panel_dx.py --byte-qkv-one-launch` compares the
two-launch byte-table path with the cooperative version. On the L40S, 24 blocks
build the table, then all 284 resident blocks synchronize before gathering the
rows needed for their tokens. The 514 KiB table and LayerNorm saves remain in
global memory. Later waves can gather from the same table.

| Batch 16, context 1,024 | Separate kernels | Combined kernel |
| --- | ---: | ---: |
| Compute kernels per step (four traced replays per arm) | 97 | 96 |
| Memory clears per step | 1 | 1 |
| Mean first-visit QKV time, µs | 46.32 | 42.98 |
| Mean whole-step time, ms | 7.765 | 7.706 |
| Whole-step GDDR traffic, MiB | 3,133.0 | 3,138.7 |

The combined version won all 12 paired timing windows. The first-visit trace
accounts for 3.34 µs of savings. The whole-step timing difference was 59.5 µs,
and the counters do not establish the source of the remainder. Logits matched
bitwise at full shape, and the maximum relative L2 error across all 17 gradients
was 9.16e-8. Masked, multi-wave, and changed-weight checks passed. The GPU
function took 20.0 seconds including profiling. [Launch counts, timings and counters](../../../runs/byte_transformer/l40s-byte-qkv-one-launch-20261205T220006Z/comparison.json).

#### LayerNorm 2 in the forward MLP

`modal run scripts/modal_l40s_panel_dx.py --ln2-mlp` compares the 96-kernel
byte-table schedule with a forward MLP that normalizes 128 complete rows per
block on each of the six visits. LayerNorm keeps the original FP32 reduction
order and rounds each row to BF16. The up projection consumes it from shared
memory. The block also writes a copy for the backward up-projection weight
gradient. The MLP keeps the previous 96 KiB of shared memory and 238 registers
per thread.

| Batch 16, context 1,024 | Separate LayerNorm 2 | Fused LayerNorm 2 |
| --- | ---: | ---: |
| Compute kernels per step, four traced replays per arm | 96 | 90 |
| Mean whole-step time, ms | 7.7755 | 7.7624 |
| Six LayerNorm 2 and MLP visits, ms | 1.0578 | 1.0493 |
| Whole-step GDDR reads, MiB | 1,053.74 | 1,059.98 |
| Whole-step GDDR writes, MiB | 2,077.37 | 2,079.27 |
| Whole-step L2 traffic, MiB | 18,583.53 | 18,534.87 |

The fused version won 11 of 12 paired timing windows. It eliminated 48 MiB
of immediate logical reads of the normalized tile. Across the six measured
regions, issued global loads fell 49.31 MiB and GDDR reads fell 0.31 MiB.
Whole-step GDDR traffic rose 8.15 MiB (0.26%). Full-shape logits matched
bitwise. All 17 matrix gradients passed, with a maximum relative L2 error of
9.09e-8. Masked, multi-wave, unaligned and changed-weight replays also passed.
The L40S function took 21.1 seconds including profiling.
[Launch counts, timings, gradients and counters](../../../runs/byte_transformer/l40s-ln2-mlp-20261205T220811Z/comparison.json).

#### GDDR traffic across the 90-kernel step

`modal run scripts/modal_l40s_panel_dx.py --step-traffic` reuses the compiled
extension and profiles every compute kernel in a warmed batch-16, context-1,024
forward/backward graph. An independent whole-graph range measured 1,055.4 MiB
of GDDR reads and 2,079.2 MiB of writes. The GPU function took 18.9 seconds.

| Kernel group, summed across six visits | GDDR reads (MiB) | GDDR writes (MiB) |
| --- | ---: | ---: |
| MLP GELU backward and dZ | 214.9 | 415.8 |
| Forward LayerNorm 2 and MLP | 8.1 | 437.1 |
| MLP input gradient and LayerNorm 2 backward | 241.3 | 122.0 |
| QKV input gradient and LayerNorm 1 backward, including first visit | 198.5 | 92.5 |
| Attention key and value backward | 166.4 | 118.4 |
| Both MLP weight gradients | 59.5 | 168.7 |
| MLP weight gradient reduction | 13.2 | 27.2 |

The largest adjacent activation handoff is GELU backward to the MLP weight
gradients. Per visit the producer writes 32 MiB of dZ and regenerates 32 MiB
of GELU output in the old preactivation buffer. The next kernel consumes both,
for 384 MiB of distinct tensor values across six visits. The later MLP input
gradient also consumes dZ. Separately, MLP forward saves 192 MiB of
preactivations across six visits for GELU backward. Hardware counters attribute
reads and writes to the kernel interval, aggregate its operands and can include
writeback of earlier dirty cache lines. They do not identify physical bytes
for any single handoff. [All 90 kernel rows and whole-graph counters](../../../runs/byte_transformer/l40s-step-traffic-20261205T221222Z/comparison.json).

#### GELU backward and both MLP weight gradients in one kernel

`modal run scripts/modal_l40s_panel_dx.py --gelu-dw` compares the 90-kernel
schedule with `staged_loop_gelu_dw` on the same L40S. On each visit a block
regenerates GELU(Z) in shared memory, uses it for the down-weight gradient,
and uses dZ for the up-weight gradient. It writes BF16 dZ once for the later
input-gradient kernel. Both versions use the same FP32 split-gradient reduction.

| Batch 16, context 1,024, width 256 | Separate | Fused |
| --- | ---: | ---: |
| Compute launches per replay, plus one memory clear each | 90 | 84 |
| Mean forward, loss and backward (ms) | 7.800 | 8.238 |
| Six GELU and weight-gradient regions combined (ms) | 1.387 | 1.793 |
| Whole-step GDDR reads (MiB) | 1,060.5 | 1,116.9 |
| Whole-step GDDR writes (MiB) | 2,079.1 | 1,858.1 |
| Six regions, GDDR writes (MiB) | 561.4 | 399.1 |
| Six regions, issued global load sectors (MiB) | 2,496 | 4,164 |
| Six regions, L2 traffic (MiB) | 2,998.3 | 6,872.0 |

Four traced replays per schedule confirmed the launch counts. Fusion eliminated
192 MiB of issued stores across the six visits. Whole-step GDDR writes fell
221.0 MiB and reads grew 56.4 MiB. The fused kernel works on 32 expansion
channels per block, so more blocks load the same normalized inputs and incoming
gradients than with the 128-channel CUTLASS tiles. The measured six regions
took 0.406 ms longer, accounting for most of the 0.438 ms whole-step slowdown.
The 90-kernel schedule was faster in all 12 paired windows.

Full-shape logits matched bitwise. All eight MLP weight gradients had zero
measured difference, and the largest relative L2 error over all 17 matrix
gradients was 9.37e-8 against the control. The eager-reference, masked multi-wave,
unaligned-input and changed-weight replay checks passed. The L40S function took
20.1 seconds including profiling. [Fused kernel](csrc/fused_gelu_dw.cuh) ·
[Paired timings, gradients and hardware counters](../../../runs/byte_transformer/l40s-gelu-dw-20261205T222255Z/comparison.json).

#### One-tile-ahead prefetch in attention K/V backward

`modal run scripts/modal_l40s_panel_dx.py --kv-prefetch` compares
`staged_loop_ln2_mlp` and `staged_loop_kv_prefetch` at batch 16,
context 1,024. The candidate loads the next query into an alternate shared
tile while it computes on the current query. Once all four warps finish
reading the output gradient, its buffer can receive the next tile during
the current key-gradient matmul. Both passes through the causal triangle
and their gradient accumulation order are preserved.

| Same L40S, six visits | Control | Prefetch |
| --- | ---: | ---: |
| Mean K/V backward time in the warmed trace (ms) | 0.835 | 0.825 |
| Mean Q backward time in the warmed trace (ms) | 0.6780 | 0.6786 |
| Mean whole step over 216 timed replays per arm (ms) | 7.7117 | 7.7423 |
| K/V long-scoreboard stall cycles per issued instruction | 2.35 | 1.38 |
| K/V eligible warps per scheduler per active cycle | 0.307 | 0.367 |
| K/V Tensor Core active cycles (% of peak sustained elapsed) | 42.4% | 44.6% |

The K/V region was faster in three of four warmed traces. In the separate
Nsight Compute counter capture the six K/V kernels took 0.904 and 0.889 ms.
Their GDDR reads plus writes totaled 286.5 and 285.9 MiB, respectively.
Each block used 43 KiB of dynamic shared memory. Register use rose from 233
to 246 per thread, and both kernels could keep two blocks resident per SM.

Both graphs launched 90 compute kernels and one clear. The control won 35 of
36 paired whole-step timing windows. Prefetch added 30.6 µs (0.40%) on average.
The warmed stage traces and whole-step CUDA event timings cover separate
replays, so this measurement cannot assign the difference to another kernel.
The control remains the whole-step speed reference. Full-batch logits matched
bitwise. The largest relative L2 error across the 17 matrix gradients was
9.15e-8 against the control. Both masked two-wave cases and the changed-weight
graph replay passed.

The [preliminary build](../../../runs/byte_transformer/l40s-kv-prefetch-20261205T224648Z/comparison.json)
used 238 registers per thread for its control. The final build restored the
original load instructions. All 137 original GPU code sections matched the
preceding build byte for byte, and the prefetch kernel matched the preliminary
candidate. GPU function time including profiling was 38.2 s for the preliminary
run and 35.0 s for confirmation. Compilation ran on CPU.
[CUDA implementation](csrc/flash_attn_stages.cuh) ·
[Final timings, parity and counters](../../../runs/byte_transformer/l40s-kv-prefetch-20261205T225220Z/comparison.json).

#### H100 TMA multicast for attention K/V backward

`MODAL_AUTOMOUNT=0 modal run scripts/modal_h100_kv_multicast.py` builds the
standalone SM90a probe on CPU and times the K/V backward math on one H100.
Each two-block cluster owns adjacent key tiles for the same sequence and head.
Both blocks consume the same Q and output-gradient tiles in their common causal
query suffix. Multicast copies each tile into both blocks' local shared memory.
The final run compares four paths over 24 counterbalanced timing windows.

| H100 80 GB, batch 16, length 1,024, head width 64 | One warm visit (µs) | Six distinct visits (ms) |
| --- | ---: | ---: |
| Existing four-warp `cp.async` kernel, compiled for H100 | 105.2 | 0.609 |
| Independent TMA copies, paired block placement | 115.3 | 0.680 |
| Independent TMA copies, same cluster barriers as multicast | 148.9 | 0.876 |
| Two-block TMA multicast | 147.9 | 0.872 |

At this shape, pairing reduces source tile fetches from 136 to 72 per head
for each of Q and the output gradient. This counts requests in the schedule.
The test did not collect HBM byte counters. Adding cluster synchronization to
independent TMA cost 196.7 µs over six visits. With those barriers in place,
multicast recovered 4.4 µs and won that comparison in all 24 paired windows.

All four paths produced bitwise-identical BF16 dK and dV for the six full-size
inputs and at lengths 80 and 144. The largest relative L2 difference from the
independent CPU reference on the short cases was 3.65e-5. Timings end before
inverse RoPE and cover only K/V backward. The two H100 functions took 2.51 s
combined, excluding provisioning. [CUDA probe](csrc/h100_kv_multicast_probe.cu) ·
[Four-way comparison](../../../runs/byte_transformer/h100-kv-multicast-20261205T232252873356Z/comparison.json).

#### H100 single-launch forward visit

`MODAL_AUTOMOUNT=0 uvx modal run scripts/modal_h100_fused_visit.py` compares one ordinary
loop visit on synthetic residuals at batch 16, length 1,024, width 256 and MLP width 1,024.
Each fused block owns 64 queries across all four heads. Eight blocks share projected K/V
through cluster shared memory. The second cluster for each sequence projects the first
half's K/V again. Output projection, both residual additions, LayerNorm 2 and the MLP use
local shared memory or registers. The primary control runs the same math as four kernels.
Both paths produce only the final residual. The existing four training stages also write
the activations used by backward.

| Mean per ordinary visit on the same H100 | Launches | Time (ms) | HBM read (MiB) | HBM write (MiB) |
|---|---:|---:|---:|---:|
| Existing training stages | 4 | 0.363 | 53.85 | 116.60 |
| Matched output-only stages | 4 | 1.918 | 39.16 | 64.51 |
| Fused output-only visit | 1 | 2.740 | 16.15 | 17.33 |

All 16,777,216 final FP32 values across four batches matched the output-only control bitwise.
The relative L2 difference from the training path was 0.0000467. Fusion cut total HBM
traffic by 67.7% versus the matched control and took 42.9% longer. The fused block uses
210 KiB of shared memory and the compiler reported zero register spills. Timings use
unprofiled CUDA events. HBM bytes come from separate warmed Nsight Compute ranges.
[Kernel](csrc/h100_visit_kernels.cu) · [Run and counters](../../../runs/byte_transformer/h100-fused-visit-20261205T235707879810Z/comparison.json).

#### Hopper asynchronous projections in the fused visit

The `hopper` arm of the same benchmark uses two 8 KiB weight slots. TMA fills one while
two warpgroups multiply from the other. A transaction barrier signals that a slot is full.
After the four 64×32×16 WGMMA instructions for a panel complete, each warpgroup releases
the slot. The producer waits for both releases before refilling it. All six weight projections
(Q, K, V, attention output, MLP up and MLP down) use this path. The MLP projects 64 rows at
once. Attention score and value products still use warp-level MMA, and K/V exchange still
uses cluster shared memory.

| Same H100, one ordinary visit | Kernels | Mean time (ms) | HBM read (MiB) | HBM write (MiB) |
|---|---:|---:|---:|---:|
| Existing stages with backward saves | 4 | 0.359 | 53.75 | 114.87 |
| Four output-only stages | 4 | 1.883 | 38.86 | 64.94 |
| Previous fused visit | 1 | 2.691 | 16.14 | 17.87 |
| Fused visit with TMA and WGMMA | 1 | 1.777 | 16.13 | 17.51 |

The Hopper arm matched all 16,777,216 output values from the four output-only stages
bitwise. Twelve more graph replays reproduced those outputs. Relative L2 error against
the training stages was 0.0000467. The SM90a binary contains `HGMMA`, `UTMALDG` and
transaction-barrier instructions, with 107 registers per thread and no register spills.
Tensor-pipe active cycles were 1.72% of peak sustained elapsed cycles for the Hopper arm
and 1.56% for the previous fused arm. The experiment changes both the dense projection
pipeline and the MLP tile size.
[Projection pipeline](csrc/h100_visit_wgmma.cuh) · [Timings, counters and instruction evidence](../../../runs/byte_transformer/h100-fused-visit-20261206T000346012718Z/comparison.json).

#### Where the four-launch forward rewrite lost time

`MODAL_AUTOMOUNT=0 uvx modal run scripts/modal_h100_visit_diagnose.py` reuses the verified
binary from the four-arm H100 run. Nsight Compute profiled each stage on one H100 with
warmed inputs, the same weights, and cache and clock controls disabled.

| Ordinary visit, GPU duration (µs) | Existing training kernels | Four-launch output-only rewrite | Extra time (µs) |
|---|---:|---:|---:|
| LayerNorm 1, QKV and RoPE | 82.4 | 256.3 | 173.8 |
| Causal attention | 87.1 | 956.7 | 869.5 |
| Output projection and residual | 36.4 | 96.6 | 60.2 |
| LayerNorm 2, MLP and residual | 167.4 | 639.0 | 471.6 |

Attention accounts for 55% of the extra GPU time. The original keeps scores, softmax
fragments and output accumulators in registers. The rewrite moves them through shared
memory between matrix operations. Shared-load bank conflicts increased from zero to
65.7 million and tensor-pipe active cycles dropped from 16.09% to 1.46% of peak sustained
elapsed cycles. The MLP accounts for another 30%. The rewritten weight loads serve
16 rows per warp tile, while the original stages weights for 128 rows per block.
MLP L2 traffic increased from 199 to 602 MiB. These durations are from counter collection;
the preceding four-arm benchmark reports unprofiled CUDA-event timings.
[Per-stage profile](../../../runs/byte_transformer/h100-visit-diagnosis-20261206T001056361574Z/comparison.json).

#### Reusing tiles between the original H100 forward stages

`scripts/modal_h100_preserve_visit.py` compares one ordinary training forward visit at
batch 16, sequence length 1,024, width 256 and MLP width 1,024. It checks the output
and every saved activation against the original four-launch visit on four synthetic
inputs. It times all 24 orderings of the four variants with CUDA events. Nsight Compute
measures HBM reads, HBM writes and L2 traffic over a whole warmed visit in a separate run.

The attention-to-projection variant keeps scores, probabilities and output accumulators
in registers through the existing causal attention loop. Four blocks own the four heads
for the same 64 tokens. Each saves its rounded head output for backward and sends the
same 8 KiB tile to its three peers through Hopper distributed shared memory. Each block
then projects 64 output channels from the four local tiles. The full visit is callable
through `launch_h100_visit_attention_handoff`.

The projection-to-MLP variant gives one block 128 rows and all 256 output channels.
Its two four-warp groups each compute a 128-column projection tile, save the FP32
residual for backward and keep a shared copy for LayerNorm 2 and the MLP's residual
addition. The block uses 224 KiB of shared memory. A separate launch-order experiment
interleaves the original QKV and attention kernels for groups of eight sequences to
improve QKV cache residency.

| H100 forward visit | Launches | Mean time (µs) | HBM read (MiB) | HBM write (MiB) | L2 traffic (MiB) |
|---|---:|---:|---:|---:|---:|
| Original | 4 | 364.4 | 53.9 | 115.9 | 741.4 |
| Attention → output projection | 3 | 359.8 | 70.0 | 117.2 | 791.1 |
| Output projection → LayerNorm 2 and MLP | 3 | 364.5 | 36.6 | 113.7 | 661.8 |
| QKV → attention in groups of eight | 6 | 435.3 | 53.8 | 115.8 | 719.6 |

All three variants matched the reference bit for bit on all 14 tensors. The four
reference kernels' GPU instruction sections matched the earlier H100 executable byte for
byte. Attention-to-projection reduced mean forward time by 4.6–4.7 µs over three runs.
The per-kernel profile places the extra HBM reads in both the fused pair (28.5 MiB,
previously 18.9 MiB combined) and the following MLP (24.7 MiB, previously 18.5 MiB).
Projection-to-MLP removed 17.3 MiB of HBM reads and 79.6 MiB of L2 traffic in the final
run with a 0.1 µs change in mean time. The measurements cover one ordinary visit.
[Final benchmark](../../../runs/byte_transformer/h100-preserved-visit-20261206T002634365715Z/comparison.json)
and [repeat timing](../../../runs/byte_transformer/h100-preserved-visit-20261206T002443480272Z/comparison.json).

#### Original four-launch visit on L40S and H100

`scripts/modal_original_visit_devices.py` runs the original forward visit on both GPUs
using one executable with native code for each architecture. Both use the same four
inputs, weights, training buffers, 64 warmup windows and 96 measured windows at batch 16,
length 1,024 and width 256. Each window cycles through all four inputs.

| Ordinary forward visit (µs) | L40S | H100 |
|---|---:|---:|
| Full visit, mean CUDA-event time | 390.7 | 361.7 |
| LayerNorm 1, QKV and RoPE, profiled | 109.3 | 82.0 |
| Causal attention, profiled | 91.6 | 86.3 |
| Output projection and residual, profiled | 22.7 | 35.9 |
| LayerNorm 2, MLP and residual, profiled | 172.0 | 167.9 |

The hardware switch reduced mean forward time by 7.4%. In the separate kernel profile,
the output projection read 0.18 MiB from device memory on the L40S and 16.28 MiB on
the H100. All outputs were finite and repeatable on each device. Their fingerprints
differed across devices. [Matched timings and counters](../../../runs/byte_transformer/original-visit-devices-20261206T003151539434Z/comparison.json).

#### Hopper async GEMMs in the original four-stage visit

`scripts/modal_h100_original_async.py` compares replacements for QKV, causal attention,
output projection and the MLP. Each trial retains four launches, the original model
shape and the activations saved for backward. The launcher accepts an
`H100AsyncSchedule` in that stage order. A zero selects the original stage.

| Original stage or visit | Original (µs) | Selected Hopper schedule (µs) |
|---|---:|---:|
| LayerNorm 1, QKV and RoPE | 82.0 | 70.5 |
| Causal attention | 86.7 | 50.5 |
| Output projection and residual | 36.5 | 24.9 |
| LayerNorm 2, MLP and residual | 167.7 | 108.9 |
| Four-launch visit, unprofiled mean | 363.9 | 248.2 |

The selected schedule `{1, 1, 2, 1}` uses a 64-row normalized tile for all six QKV
output tiles, separate K/V readiness with serial score tiles, early output residual
loads, and one pending MLP up panel with two weight slots. Initialize the reference,
projection, attention and MLP launchers once as in `h100_original_async_bench.cu`,
then call `launch_h100_async_visit` with this schedule. The benchmark uses batch 16,
1,024 tokens, width 256 and MLP width 1,024. The visit won all 32 paired CUDA-event
windows. A separate paired measurement returned 249.2 µs against 365.2 µs.
The stage rows come from separate Nsight profiles of the complete baseline and
selected configurations. Direct and graph launches matched all 14 tensors bit for
bit on four inputs for every variant in the confirmation.

| Pending MLP up panels | Registers/thread | Profiled MLP (µs) | Largest tested cap with a spill | Smallest tested cap without a spill |
|---:|---:|---:|---:|---:|
| 1 | 196 | 109.2 | 160 | 192 |
| 2 | 225 | 118.7 | 192 | 224 |
| 3 | 255 | 123.9 | 240 | 255 (native) |
| 4 | 254 | 117.0 | 224 | 240 |

All four native MLP variants had zero ptxas spill stores and loads and zero measured
local-memory sectors. The cap sweep compiled the same computations with explicit
register budgets on CPU. For instance, three pending panels at a 240-register cap
produced 52 bytes each of static spill loads and stores. Those figures describe the
compiled instructions. The native timing and traffic rows describe the measured H100.
The fourth panel raises shared storage to about 226 KiB per block. A fifth would exceed
the per-block shared-memory limit with this layout. A fast producer waits when its
slots fill. Register pressure rises when a deeper compiled schedule extends the live
ranges of operands or accumulators. [Timings, per-tensor comparisons, counters and register sweep](../../../runs/byte_transformer/h100-original-async-20261206T005103254305Z/comparison.json)
and [NVIDIA Hopper Tuning Guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html).

The targeted `--attention-check` run tested scheduling the next query–key product
during the current softmax. The first lookahead compiled to a full warpgroup wait
after every matrix instruction. In the second, a separate score fragment let the
compiler put the scalar softmax between issuing the next score product and waiting for it.
These variants took 56.5 and 53.4 µs, respectively, versus 50.7 µs for serial score
tiles with separate key and value readiness. All outputs and the backward tape matched
bitwise. The selected four-stage visit was 249.9 µs versus 366.1 µs in this run.
The three measured GPU functions for the investigation totaled 83.3 seconds.
[Targeted timings and compiled wait counts](../../../runs/byte_transformer/h100-attention-lookahead-20261206T005428786489Z/comparison.json).

`scripts/modal_h100_visit_diagnose.py --optimized` profiles the verified four-stage
binary directly. The following counters average over active scheduler cycles.

| Selected H100 stage | Resident warps per scheduler | Ready warps per scheduler | Cycles issuing an instruction | Long-scoreboard stalls per issued instruction |
|---|---:|---:|---:|---:|
| QKV | 1.94 | 0.20 | 17.6% | 5.09 |
| Causal attention | 1.97 | 0.73 | 49.7% | 0.27 |
| Output projection | 1.95 | 0.11 | 8.6% | 11.10 |
| MLP | 1.99 | 0.48 | 35.3% | 2.06 |

The MLP ran one 256-thread block per active SM. It processes 32 up-projection,
GELU and down-projection panels per block. Load-result dependencies were the largest
stall category in QKV, output projection and MLP. These counters cover entire kernels
and do not attribute a dependency to a particular source load. At the measured HBM
traffic and the published BF16 and HBM peaks, taking the larger of compute and HBM
time for each sequential stage gives an optimistic 59 µs floor for the 248 µs visit.
The profile used 10.4 H100 function-seconds. [Scheduler and memory counters](../../../runs/byte_transformer/h100-optimized-stalls-20261206T010142366704Z/comparison.json).

## Model and checkpoint setup

```python
import torch
from experiments.byte_transformer.model import ByteTransformer
from experiments.byte_transformer.optimizers import make_optimizer
from src.kernels.l40s import enable_l40s_megakernel

ck = torch.load("trained.pt", map_location="cpu", weights_only=True)
model = ByteTransformer(**ck["config"])
model.load_state_dict(ck["model"], strict=True)
model.cuda()

# Freezes every non-2D parameter and returns the external optimizer used below.
optimizer = make_optimizer(model, "anvil2-only", total_steps=1000, cautious_decay=True)
wrapped = enable_l40s_megakernel(model, wave_size=4)
```

The checkpoint must be the supported architecture: width 256, 4 heads, 4 physical
layers, shared middle blocks applied as `[0, 1, 2, 1, 2, 3]`, RoPE attention,
exact GELU, context at most 1024, no PPM input and no KV taps. All 17 2D matrices
must remain trainable; all biases and LayerNorm vectors must be frozen.

## Autograd-compatible use

```python
loss, _ = wrapped.forward_loss(x, y)
loss.backward()       # scales and copies the fused kernel gradients
optimizer.step()
optimizer.zero_grad(set_to_none=True)
```

`forward_loss(..., return_logits=True)` also returns BF16 debug logits. They are
non-differentiable; only the fused loss participates in autograd.

## Direct training-step use

```python
loss, _ = wrapped.loss_and_grads(x, y)  # populates p.grad directly
optimizer.step()
optimizer.zero_grad(set_to_none=True)
# Do not call loss.backward(); the kernel has already produced the gradients.
```

The wrapper does not clip gradients, step an optimizer or otherwise update
weights. Use the external optimizer as shown in both paths.

## Input and numerical contract

- `x` and `y` are contiguous CUDA `int64` tensors of shape `[B, T]` on one device.
- `T` is a positive multiple of 16 and at most 1024; `wave_size` divides `B`.
- Input token IDs must be in `[0, 255]`; targets must be in `[0, 255]` or
  exactly `-100`. Malformed device data triggers a CUDA trap, normally surfaced
  as an asynchronous CUDA error rather than memory corruption.
- Parameters are FP32. The kernel casts matrix operands to BF16, rounds linear
  biases before adding them, applies the documented BF16 RoPE/LayerNorm backward
  rounding boundaries and accumulates weight gradients in FP32. Reduction order
  differs from PyTorch, so exact bitwise parity is not expected.
- If every target is ignored, the loss is NaN and all 17 matrix gradients are zero.

## Local verification

CPU reference/unit tests:

```bash
.venv/bin/python -m unittest -v src.kernels.l40s.test_l40s_megakernel
```

Offline device-object compile (requires the local CUDA 12.8 Docker image):

```bash
docker run --rm --pull=never --network=none \
  -v "$PWD/src/kernels/l40s/csrc:/src:ro" \
  --entrypoint /usr/local/cuda/bin/nvcc gpusim-accel-sim:cuda12.8 \
  -std=c++17 -O3 -arch=sm_89 --expt-relaxed-constexpr -lineinfo -Xptxas=-v \
  -c /src/megakernel.cu -o /tmp/kernel.o
```

Optional numerical verification and benchmark on a physical NVIDIA L40S:

```bash
.venv/bin/python -m src.kernels.l40s.verify_l40s --verify-only --checkpoint trained.pt
.venv/bin/python -m src.kernels.l40s.verify_l40s --checkpoint trained.pt
```
