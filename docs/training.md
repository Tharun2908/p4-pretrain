# P4 Training Systems — Benchmark Results

[Project overview](../README.md) · [Reproduction guide](reproduce.md) · [Experiment history](p4_lab_log.md)

M0–M5 cover the interconnect, data preparation, single-device training and distributed baselines. [M6](#m6--precision-and-held-out-loss) adds real-data convergence. [M7](#m7--profiling-and-optimization) covers profiling and bucket experiments on one, two and four B200s through December 29, 2026.

## M0-B200 — Interconnect validation

On 2026-11-04, four B200 GPUs on `cl-worker36` passed a
four-rank FP32 NCCL all-reduce correctness test. The topology
reported `NV18` between GPU pairs.

The benchmark swept message sizes from 1 MiB to 2 GiB,
using five warmup iterations and 20 measured iterations
per size.

| Run | Peak algorithm bandwidth | Ring-equivalent bus bandwidth | Best size |
|---|---:|---:|---:|
| M0-B200-001 | 434.0 GB/s | 651.1 GB/s | 2 GiB |
| M0-B200-002 | 433.6 GB/s | 650.5 GB/s | 2 GiB |

The repeat differed by approximately 0.09% in peak
algorithm bandwidth. Bandwidth continued increasing
through the largest tested message.

**Prediction quality:** The original M0-B200-001 prediction
only specified bandwidth above the historical A100
130.2 GB/s reference. This was too broad to be a useful
quantitative performance forecast. The original prediction
is preserved in the JSON record, not rewritten after
observing the result.

**NCCL algorithm follow-up (2026-11-05):** A controlled
Ring/NVLS/AUTO comparison resolved the earlier uncertainty.
NCCL logs confirmed that automatic selection used Ring at
every tested message size.

| Mode | 32 MiB algbw | 2 GiB algbw | 2 GiB ring-equivalent busbw |
|---|---:|---:|---:|
| Ring, corrected timing | 281.8 GB/s | 434.2 GB/s | 651.3 GB/s |
| Forced NVLS | 174.6 GB/s | 428.1 GB/s | 642.1 GB/s |
| Automatic | 281.5 GB/s | 432.9 GB/s | 649.4 GB/s |

At 32 MiB, NVLS was 38.0% slower than Ring. At 2 GiB,
the gap narrowed to 1.4%. The original NVLS run failed
because the timing instrumentation attempted an unsupported
FP64 all-reduce; the corrected FP32 SUM timing implementation
succeeded. A Ring repeat under the corrected implementation
provided the controlled comparison.

These results apply to this single-node FP32 workload.
Ring-equivalent bus bandwidth is not a direct measurement
of physical NVLink traffic.

**Follow-up artifacts:** `runs/M0-B200-RING-001.json`,
`runs/M0-B200-RING-002.json`, `runs/M0-B200-NVLS-002.json`,
and `runs/M0-B200-AUTO-001.json`.

**Artifacts:** `runs/M0-B200-001.json`,
`runs/M0-B200-002.json`.

## M1 — Single-GPU BF16 baseline

### Experimental setup

- **Hardware:** 1×NVIDIA B200 on `cl-worker36` (device total memory ≈183 GiB), NVIDIA driver 580.196.07; PyTorch 2.8.0+cu128; BF16 autocast; CUDA 12.8 runtime.
- **Architectures:** GPT-125M (≈124.5M parameters; 12 layers, 12 heads, width 768, head dimension 64) and GPT-1.3B (≈1.314B parameters; 24 layers, 16 heads, width 2048, head dimension 128). Both use 1024-token sequence length and padded vocabulary size 50304.
- **Workload:** synthetic token batches generated on device, pool of eight; `micro_bs=16`, `grad_accum=1`, 16,384 tokens per optimizer step; 200 steps after first step, 50 unmeasured warmup steps, 150 measured steps. Same model optimizer and data setup across each controlled pair. Input pipeline cost is intentionally excluded.
- **Optimization:** fused AdamW; BF16 autocast; native SDPA. `--compile` toggles `torch.compile`; SDPA backend pinned `flash` or `cudnn`; **profiled operation names verified** before accepting a measured run.
- **Measurement:** CUDA synchronized once per 10-step timing window, excluding warmup and periodic logging; aggregate tokens/sec, model FLOPs utilization (MFU), and `torch.cuda.max_memory_allocated()`. p50/p95 are **percentiles of 10-step window-averaged times**. First-step times include compilation, initialization/autotuning and cache effects, not isolated compiler duration.
- **MFU convention:** model training FLOPs/token ≈ `6 × non-embedding params + 12 × layers × heads × head_dim × sequence_length`; divide throughput × estimated FLOPs/token by **2.25e15 dense BF16 FLOP/s**. Approximate values: 0.855G FLOPs/token (125M), 8.47G (1.3B). This is *model FLOPs* over hardware peak, not the fraction of all SM cycles that perform useful compute.
- **Known causal-attention overcount:** the conventional `12LHQT` attention term assumes full `T×T` attention. Fused **causal** Flash/cuDNN kernels can skip much of the masked upper triangle, so this MFU **overcredits** FLOPs that need not execute. A rough half-of-attention-term adjustment implies about **6.5–7% relative overstatement at GPT-125M and 3.5–4% at GPT-1.3B**, ignoring tile/diagonal implementation details. For example, the five reported MFUs would be approximately **16.4%, 24.3%, 33.1%, 38.4%, 41.3%** under that *heuristic*, **not** profiler-counted executed-FLOP estimates. Published-convention results below are intentionally **unchanged** for comparability; same-model, same-context throughput ratios are unaffected.

### Five-run controlled baseline table

| Run | Model | Execution | Observed SDPA | Throughput (tok/s) | MFU | Step p50† | Peak allocated | First step‡ |
|---|---|---|---|---:|---:|---:|---:|---:|
| M1-001 | GPT-125M | Eager | Flash | 461,503 | 17.54% | 35.4 ms | 17.2 GB | 1.0 s |
| M1-002 | GPT-125M | Compiled | Flash | 685,273.5 | 26.05% | 23.9 ms | 12.3 GB | 11.8 s |
| M1-003 | GPT-1.3B | Eager | Flash | 91,087 | 34.30% | 179.6 ms | 57.5 GB | 1.7 s |
| M1-004 | GPT-1.3B | Compiled | Flash | 105,819 | 39.85% | 154.9 ms | 52.8 GB | 23.2 s |
| M1-005 | GPT-1.3B | Compiled | cuDNN | 113,663 | 42.81% | 143.9 ms | 52.8 GB | 3.4 s (warm cache) |

† A quantile of **window average** step times, not per-step latency. ‡ First step includes first-touch/autotune/compile overhead; M1-005 has a warm compiler cache and is not directly comparable as cold compile duration.

### Controlled comparisons

| Change | Baseline | Variant | Token throughput gain | MFU difference | Peak allocated memory difference |
|---|---:|---:|---:|---:|---:|
| `torch.compile` at GPT-125M, Flash fixed | M1-001 | M1-002 | **+48.5% (1.485×)** | +8.51 percentage points | **−28.5%** |
| `torch.compile` at GPT-1.3B, Flash fixed | M1-003 | M1-004 | **+16.2% (1.162×)** | +5.55 percentage points | **−8.2%** |
| cuDNN instead of Flash at compiled GPT-1.3B | M1-004 | M1-005 | **+7.41% (1.074×)** | +2.96 percentage points | 0.0% at reported precision |

### M1-006…009 — Compiled GPT-125M micro-batch scaling

The original five-run protocol fixed micro-batch 16 to isolate model-size/compiler/backend comparisons. A separate **batch-size sweep** tests whether the relatively low 125M MFU can be substantially improved just by providing more token rows to the GPU. Configuration remained 1×B200, GPT-125M, BF16, compiled Flash Attention (**fwd+bwd profiler-verified**), sequence length 1024, grad_accum 1, 200 post-initial steps (50 warmup + 150 measured; initial step 0 timed separately), repeated synthetic on-device batches. The batch size was varied; **effective global optimizer batch therefore varied too**, so these are systems-performance comparisons, not equal-batch training-quality experiments.

| Run | Micro-batch | Tokens/step | Throughput (tok/s) | MFU* | Step p50† | Peak allocated | Gain over prior batch |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1-006 | 16 | 16,384 | **686,697** | **26.11%** | 23.9 ms | 12.3 GB | — |
| M1-007 | 32 | 32,768 | **723,974** | **27.52%** | 45.2 ms | 22.8 GB | +5.43% |
| M1-008 | 64 | 65,536 | **757,145** | **28.78%** | 86.6 ms | 43.7 GB | +4.58% |
| M1-009 | 128 | 131,072 | **774,236** | **29.43%** | 169.5 ms | 85.6 GB | +2.26% |

*Unadjusted conventional MFU (causal-attention overcount disclosed above). † p50 over ten-step **window mean** times, not individually instrumented steps. Throughput is cumulative over the 150 measured steps.*

**Prediction calibration (original forecasts unchanged):** before the sweep, predictions for batches 16/32/64/128 were **685K/850K/1.0M/1.1M tok/s** and **26%/32%/38%/42% MFU**, respectively. M1-006 landed **+0.25%** relative to its 685K forecast; M1-007, M1-008, and M1-009 throughput came in **14.83%, 24.29%, and 29.61% below** their original forecasts. After M1-007, the expectation for M1-008 was revised to 750K–800K and was met. After M1-008, M1-009 was revised to 775K–800K and finished 764 tok/s below that range; none of those conditional revisions replaced the preregistered forecasts. Exact command/prediction wording is preserved in [`p4_lab_log.md`](p4_lab_log.md) and the run JSONs.

**Measured tradeoff:** batch 16→128 increased throughput by **12.75%** while peak allocated memory increased from **12.3 to 85.6 GB (6.96×)**. The incremental token-throughput benefit shrank with each batch doubling, even as memory rose steeply. The batch-16 repeat M1-006 reproduced M1-002 throughput to **+0.21%**. Batch 16 is therefore a reasonable **memory-efficient starting point** for M3; batch 32 may be considered if a small per-GPU speed improvement is worth the extra memory. These runs alone do not establish the best setting for fixed global batch size, model quality, power efficiency, or other models.

### Post-hoc two-parameter batch-scaling fit (M1-006…009)

The four measured *mean* step times (computed as `tokens_per_step / cumulative_tokens_per_second`, rather than the reported window-mean p50) admit the following ordinary least-squares model:

`mean_step_time ≈ 3.463 ms + 1.266 µs × tokens_per_step`

| Micro-batch | Measured mean step | Fitted mean step | Relative fit error |
|---:|---:|---:|---:|
| 16 | 23.86 ms | 24.20 ms | +1.45% |
| 32 | 45.26 ms | 44.95 ms | -0.70% |
| 64 | 86.56 ms | 86.43 ms | -0.15% |
| 128 | 169.29 ms | 169.39 ms | +0.06% |

The maximum absolute relative residual is **1.45%**. In this *empirical model*, the non-amortizing intercept is about **14.5%** of the observed batch-16 step. Taking batch size to infinity *within the fitted relationship* gives an asymptotic throughput of **≈790K tok/s** (≈**30.0% reported MFU**); batch 16 already delivers **≈87%** of that extrapolated limit. Only ≈**3.9 MFU percentage points** could be recovered from compiled 125M batch-16 performance by eliminating this model's amortizable fixed cost. This is smaller than the **13.74-point** observed difference versus compiled 1.3B / Flash at batch 16 (26.11% versus 39.85%). The remaining ≈**9.8 points** are *not explained by this particular 125M batch-overhead model*; they are **not a measured per-operator or model-width attribution**.

**Scope of the fit.** The four data points describe batches 16–128. The small residuals on those same observations cannot establish a universal MFU limit. The [M7 follow-up](#m7--profiling-and-optimization) compares the fit with traced kernel families and gaps. Its intercept estimates depend on the batch range and timing method.

At batch 16 each MLP matrix multiplication already has 16,384 token rows. The narrow model exceeded the original single-digit MFU forecast. Throughput declined modestly during some batch-64 and batch-128 runs. No clock, power or temperature traces were collected to explain the drift.

### Predictions and calibration

The preregistered predictions were **not retroactively edited**. Later conditional estimates were written before their associated runs using already-observed earlier M1 results; these are distinguished from original prior estimates in [`p4_lab_log.md`](p4_lab_log.md).

| Run | Original expectation | Observation | What we learned |
|---|---|---|---|
| M1-001 | 5% MFU, ≈132K tok/s | 17.54%, 461.5K | small-model prior underestimated GPU utilization by ~3.5× at 16K tokens/step |
| M1-002 | 8% MFU, ≈211K tok/s | 26.05%, 685.3K | compiler benefit larger than original and revised priors |
| M1-003 | 15% MFU, ≈40K tok/s | 34.30%, 91.1K | larger model improved measured MFU despite lower tokens/sec |
| M1-004 | 20% MFU, ≈53K tok/s | 39.85%, 105.8K | revised 38–45% range, conditional on M1-003, captured result |
| M1-005 | cuDNN ≈5% faster than Flash | cuDNN 7.41% faster | direction correct; result specific to this configuration |

### Interpretation and limitations

1. **Model size:** with identical 16,384-token steps and BF16 precision, GPT-1.3B eager achieved 34.30% MFU versus GPT-125M eager's 17.54%. The [later compiled Flash profiles](../experiments/m7/step110/README.md) put GEMM at 53.49% of the 1.3B step and 36.32% of the 125M step. The profiles cover compiled execution, so they cannot isolate the cause of the eager MFU difference.
2. **Compilation:** compiled throughput rose by 48.5% at 125M, but only 16.2% at 1.3B. Peak allocated memory fell in both cases. The [M7 profiles](../experiments/m7/README.md) describe compiled workloads. Isolating the contribution of fusion would also require matched eager traces.
3. **Attention backend:** at compiled GPT-1.3B (sequence length 1024, head_dim 128), cuDNN outperformed Flash by 7.41%. Neither result establishes which is best for other head dimensions, sequence lengths or library versions.
4. **Backend-identity failure caught:** an initial M1-005 attempt requested cuDNN but executed Flash kernels and was **rejected** by `verify_backend`, rather than silently counted. A separate `TORCHINDUCTOR_CACHE_DIR` was associated with correct cuDNN dispatch in a diagnostic and full run. Incorrect cache reuse is a leading hypothesis, **not a conclusively isolated local root cause**. The permanent `run_train.sh` launcher now isolates Inductor cache directories by requested SDPA backend before Python startup; subsequent compiled tiny Flash/cuDNN smoke runs both verified their actual fwd/bwd kernels. See `ISSUE-004` in the lab log.
5. **Statistical and scope limitations:** each configuration has a single official 150-measured-step run, except the compiled GPT-125M batch-16 configuration, repeated as M1-006. Minor drift was observed in longer 1.3B runs and in batch-64/128 cumulative throughput; no cross-run confidence intervals or hardware clock/thermal trace. The causal-attention estimator issue is recorded separately as reconstructed `ISSUE-005`. Loss values on repeated random synthetic batches do **not** validate generalization, data preparation or a realistic pretraining loss curve. No data-loader throughput, multi-GPU scaling, FSDP or tensor-parallel results are implied by M1.

### Reproducing from saved artifacts

Each measured run produced `runs/M1-00{1..9}.json` (nine JSON artifacts), containing the run configuration, environment information, predictions, observed attention operations, and metrics. Original and conditional predictions and the experiment rationale are preserved in [`p4_lab_log.md`](p4_lab_log.md).

```bash
source /workspace/p4/p4env.sh
python -m pytest -q -rs
python bench.py --summarize runs/
```

For future repetitions, use `bash run_train.sh ... --compile --backend flash` (or `cudnn`) to set a **separate Inductor cache directory before Python starts**; keep profiler backend verification enabled. `setup_env.sh` checks and, on supported root GPU pods, installs native compiler tools if absent, while preserving the locked Python environment on the PVC.

## M2 — Data preparation

The [500-document pilot](p4_lab_log.md#78-m2-007--fineweb-edu-real-data-provenance-and-extraction) exercised ingestion, filtering, deduplication, splitting, tokenization and reconstruction from shards. The [later FineWeb-Edu preparation](reproduce.md#prepare-fineweb-edu) used 65,000 source documents and removed 5 exact and 10 near duplicates. The resulting 66,880,752 training tokens and 1,403,262 validation tokens supplied the M6 convergence experiment. The throughput benchmarks used synthetic data generated on the device.

## M3 — B200 DDP scaling

Seven M3 runs measured GPT-125M and GPT-1.3B on two and four B200s. M1 supplied the matched single-device references.

![Matched one- and four-device throughput and DDP efficiency](scaling.svg)

The weak-scaling protocol kept microbatch 16 per GPU,
sequence length 1024, gradient accumulation 1,
synthetic on-device data, and 150 measured steps
after 50 excluded warmup steps.

| Run | Model | GPUs | Mode | Tokens/s | Weak-scaling efficiency |
|---|---|---:|---|---:|---:|
| M3-001 | 125M | 4 | Eager | 1,734,601 | 93.96% |
| M3-002 | 125M | 4 | Compiled | 2,438,818 | 88.97% |
| M3-003 | 1.3B | 4 | Eager | 335,788 | 92.16% |
| M3-004 | 1.3B | 4 | Compiled | 366,670 | 86.63% |
| M3-005 | 125M | 2 | Compiled | 1,190,023 | 86.83% |
| M3-006 | 1.3B | 2 | Compiled | 188,660 | 89.14% |
| M3-007 | 125M | 2 | Compiled repeat | 1,222,981 | 89.23% |

Efficiency is aggregate throughput divided by GPU count
times the matched M1 single-GPU throughput.

**Findings:** Four-GPU efficiency ranged from
86.63% to 93.96% across the tested configurations.
At four GPUs, compilation improved GPT-125M throughput
by approximately 40.6% and GPT-1.3B throughput
by approximately 9.2%.

The M3-005 repeat exhibited timing variability;
M3-007 achieved approximately 2.77% higher throughput.
Separate deterministic replay tests improved loss
reproducibility, but the original source of variation
was not conclusively isolated.

These are weak-scaling measurements with increasing
global batch size, not fixed-global-batch strong scaling.
No causal communication-overhead attribution is claimed.

**Artifacts:** `runs/M3-001.json` through
`runs/M3-007.json`.

### Exploratory strong scaling

How much sooner does a fixed amount of training work finish? For compiled GPT-125M with BF16 Flash, both records below process 64 sequences of 1,024 tokens per update. Each uses one microbatch per GPU, seed 1337, 50 warmup steps and 150 measured steps. Both recorded Flash forward and backward dispatch on B200 with PyTorch 2.8.0+cu128.

| Record | Git revision | GPUs | Sequences per GPU | Global tokens/update | Tokens/s | Mean ms/update |
|---|---|---:|---:|---:|---:|---:|
| [M1-008](../runs/M1-008.json) | `3980670` | 1 | 64 | 65,536 | 757,145.4 | 86.56 |
| [M3-002](../runs/M3-002.json) | `73e0292` | 4 | 16 | 65,536 | 2,438,817.6 | 26.87 |

Mean update time is 65,536 divided by aggregate tokens/s, converted to milliseconds. The throughput ratio gives **3.221× speedup**, or **80.53% efficiency** after division by four. These means differ from the median ten-step windows stored in the records.

The original **88.97% weak-scaling efficiency** uses the same four-GPU result with [M1-002](../runs/M1-002.json) at 16 sequences on one GPU (685,273.5 tokens/s). The larger single-GPU batch processed 10.49% more tokens/s. This change in the denominator explains the entire efficiency gap. It cannot isolate communication costs.

This retrospective estimate uses one run per configuration. [Training and benchmark code changed](https://github.com/Tharun2908/p4-pretrain/compare/3980670...73e0292) between measurements. Synthetic token counts establish equal work by volume. They do not establish identical samples, gradients or time to a target loss. The [December M7 sweep](../experiments/distributed/results/README.md) used eager execution and only batch 16 for single-device references. A controlled repeat would pair batch 64 on one GPU with batch 16 per rank on four GPUs using one revision and execution mode across repeated rounds.

## M4 — ZeRO and FSDP memory tradeoffs

Four-B200 eager BF16 runs compared DDP with ZeRO-1,
ZeRO-2-like FSDP `SHARD_GRAD_OP`, and ZeRO-3-like
FSDP `FULL_SHARD`, using synthetic on-device data.

Each measured run used 50 discarded warmup steps
and 150 measured steps.

| Model | Strategy | Run | Tokens/s | Peak GB/GPU |
|---|---|---|---:|---:|
| 125M | DDP baseline | M3-001 | 1,734,601 | 17.68 |
| 125M | ZeRO-1 | M4-006 | 1,583,664 | 17.0 |
| 125M | ZeRO-2 repeat | M4-003 | 1,641,148 | 16.6 |
| 125M | ZeRO-3 | M4-002 | 1,553,383 | 16.3 |
| 1.3B | DDP baseline | M3-003 | 335,788 | 62.8 |
| 1.3B | ZeRO-1 | M4-007 | 330,372 | 54.9 |
| 1.3B | ZeRO-2 | M4-004 | 342,653 | 51.0 |
| 1.3B | ZeRO-3 | M4-005 | 340,166 | 46.3 |

At GPT-1.3B, ZeRO-3 reduced peak allocated memory by
26.2% compared with DDP (62.777 to 46.320 GB using the recorded values). ZeRO-2 reduced
it by approximately 18.8%, and ZeRO-1 by 12.5%.

The ZeRO-2 GPT-125M initial run, `M4-001`, delivered
1,380,219 tokens/s, while the repeated `M4-003`
delivered 1,641,148 tokens/s. The substantial difference
warns against treating small throughput differences
between sharding strategies as definitive.

Correctness tests covered optimizer and parameter-update
parity, sharding, and BF16 training execution. Complete
BF16/AdamW numerical reproducibility across all
strategies remains outside the verified scope.

**Artifacts:** `runs/M4-001.json` through
`runs/M4-007.json`.

## M5 — Tensor and hybrid parallelism

Four official runs benchmarked GPT-1.3B on B200 GPUs
under eager BF16 FlashAttention, sequence length 1024,
gradient clipping 0.1, synthetic data, and 90 measured
steps after 30 excluded warmup steps.

| Run | Strategy | GPUs | Tokens/step | Tokens/s | MFU | Peak GB/GPU |
|---|---|---:|---:|---:|---:|---:|
| M5-DDP2-001 | DDP=2 | 2 | 16,384 | 148,011 | 27.87% | 43.2 |
| M5-TP2-001 | TP=2 | 2 | 16,384 | 80,806 | 15.22% | 39.4 |
| M5-DDP4-001 | DDP=4 | 4 | 32,768 | 288,584 | 27.17% | 43.2 |
| M5-HYBRID-001 | TP=2 x DP=2 | 4 | 32,768 | 148,641 | 13.99% | 39.4 |

At matched tokens per step, DDP delivered approximately
1.83x TP throughput on two GPUs and 1.94x hybrid
throughput on four GPUs. TP/hybrid used approximately
3.8 GB less peak allocated memory per GPU.

These differences are not isolated TP communication
costs: DDP used fused AdamW while TP/hybrid used
single-tensor AdamW, and microbatch/communication
implementations also differed.

Distributed correctness, checkpoint-resume, and
crash-recovery tests passed. See
[`m5_tensor_parallel.md`](m5_tensor_parallel.md)
for implementation details and reproducibility limits.

**Artifacts:** `runs/M5-DDP2-001.json`,
`runs/M5-TP2-001.json`, `runs/M5-DDP4-001.json`,
`runs/M5-HYBRID-001.json`.

## M6 — Precision and held-out loss

The [synthetic benchmark matrix](m6_results.md) compares one and four B200s.
The separate [FineWeb-Edu study](../experiments/m6/README.md) trained GPT-125M
from scratch for 65,536,000 prediction targets per run. At seed 1337, final
held-out loss was 4.40908 for native BF16, 4.41090 for TE-BF16, 4.41293 for
FP8, 4.40821 for calibrated FP8 and 4.44287 for NVFP4. All five runs used
the same native BF16 evaluator.

In the first delayed-scaling backward pass, 24 of 48 projection matrices
had entirely zero gradients. Replaying the first batch before the first
optimizer update restored nonzero gradients in all 24. Across two follow-up
seeds, calibrated minus default FP8 loss averaged +0.000685 nats/token.
Keep calibration optional. All six FP8 runs first reached loss ≤ 4.5 at
the step-3,250 evaluation.

![Paired validation loss differences](../experiments/m6/results/seeds.png)

The [four-rank state check](../experiments/distributed/results/README.md) found identical AdamW counters and moments across ranks within TE-BF16, FP8 and NVFP4 at GPT-1.3B update 101. All 384 FP8 scale and history tensors per rank also matched.

## M7 — Profiling and optimization

The [four-point profile fit](../experiments/m7/step107/results/fits.csv) estimated a 2.715 ms intercept and a 1.272 µs/token slope for compiled GPT-125M with Flash. Kernel gaps contributed 1.144 ms, AdamW 0.841 ms and gradient clipping 0.374 ms to that fitted intercept. The 0.747 ms difference from the M1 intercept remains unexplained. A separate [synchronization comparison](../experiments/m7/step112/README.md) had mixed signs across three pairs.

The [one-B200 profiles and two-B200 overlap study](../experiments/m7/README.md)
use synthetic data. At batch 128, compiled GPT-125M spent 45.27 of 170.20 ms
per step on Flash attention. cuDNN reduced attention time by 22.13 ms.
Other work and gaps grew by 6.14 ms. The resulting 15.99 ms saving closely
matches the independent median paired benchmark saving of 15.98 ms.
Across three pairs, throughput improved 10.55% and MFU rose 3.138 percentage
points. These measurements do not establish a quality difference between backends.

For eager two-rank DDP, the apparent +0.828% median improvement at 100 MiB
fell to +0.012% when comparing typical window durations. The timing metric
matters because a few slow windows affected cumulative throughput. Retain
25 MiB as the reference.

In the [four-rank sweep](../experiments/distributed/results/README.md), 100 MiB reached 1,724,300 tok/s and 93.82% matched weak-scaling efficiency. Its +1.719% median paired gain became −0.177% by p50 timing. All 80 final collective observations fell outside other GPU kernels. The five-step profiles were collected separately from the timing runs.

## Measurement provenance and remaining work

- **M0-B200, M1, M3, M4, M5:** Benchmarks recorded
  and linked to their original JSON artifacts.
- **M2:** CPU data-pipeline implementation and evidence
  are documented in `p4_lab_log.md`, Section 7.
- **Historical correction (2026-11-05):** Commit
  `884955d` corrected `warmup_steps_discarded` metadata
  in 27 M1/M3/M4/M5 JSON records. Each contains an
  explicit correction annotation. Original metric values
  were preserved; this was not a benchmark rerun.
- **M6:** Exact FP8 GEMM operand types remain unverified.
- **M7:** Hardware counters were restricted during profiling, so kernel shares alone
  cannot establish memory or compute saturation.
- **Distributed validation:** The [four-rank protocol](../experiments/distributed/README.md) describes the December 29 runs and evidence checks. The two-rank pilot remains a separate result.
- **Infrastructure:** The [topology record](p4_lab_log.md#dec-010--b200-nvlink-and-host-numa-topology) and [NCCL algorithm comparison](#m0-b200--interconnect-validation) document the measured node.
