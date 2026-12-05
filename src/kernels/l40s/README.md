# L40S training megakernel

Experimental persistent SM89 CUDA megakernel for the exact 3.23M-parameter looped
RoPE byte Transformer. It fuses forward, mean cross-entropy and matrix-gradient
backward into one cooperative kernel launch. The **original**, dynamically
scheduled implementation's [Modal L40S smoke check](../../../runs/byte_transformer/l40s-megakernel-smoke-20261205T002427Z/comparison.json)
compiled and ran the extension with the 100 MB checkpoint. All 17 matrix gradients
met tolerance on both synthetic batches, but logits exceeded the 0.5% relative
L2 limit on both. Forward parity is not established. In a separate
[L40S timing run](../../../runs/byte_transformer/l40s-megakernel-performance-20261205T004426Z/comparison.json)
at batch 16 and context 1024, compiled BF16 PyTorch took 8.46 ms for forward,
loss and backward. The fastest tested megakernel setting (wave 16) took 19.39 ms;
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
