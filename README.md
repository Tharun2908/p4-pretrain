# P4 · Distributed GPT pretraining in PyTorch

A GPT training system and a set of single-node experiments on NVIDIA B200 GPUs. P4 measures how compilation, parallelism and numerical precision affect **training speed, memory use and held-out loss**. The project includes a decoder-only Transformer, a web-text pipeline, distributed checkpoint recovery and the scripts behind the measurements.

[Benchmark report](docs/training.md) · [Reproduction guide](docs/reproduce.md) · [FineWeb-Edu study](experiments/m6/README.md) · [Profiler analysis](experiments/m7/README.md) · [Lab log](docs/p4_lab_log.md)

## Scaling from one GPU to four

Compiled GPT-125M processed **2.44 million tokens/s** on four B200s. Eager execution reached **93.96% weak-scaling efficiency**, compared with **88.97%** for the compiled model. Compilation raised the single-GPU baseline enough that the faster four-GPU run retained a smaller fraction of ideal scaling.

![Four-B200 DDP throughput and efficiency for eager and compiled GPT-125M and GPT-1.3B. Weak scaling ranges from 86.63% to 93.96%. Exploratory strong scaling reaches 80.53% for compiled GPT-125M.](docs/scaling.svg)

For weak scaling, each GPU processed 16 sequences of 1,024 tokens. Scaling from one GPU to four increased the global batch from 16,384 to 65,536 tokens per update. The [matched M1 and M3 runs](docs/training.md#m3--b200-ddp-scaling) used synthetic batches already on the GPU, so these numbers exclude data loading. The [figure generator](docs/scaling.py) reads the original JSON records.

**How much faster is the same update?** At a fixed 65,536 tokens per update, compiled GPT-125M took an estimated 86.56 ms on one B200 and 26.87 ms on four. That gives **3.22× speedup and 80.53% strong-scaling efficiency**. This [exploratory comparison](docs/training.md#exploratory-strong-scaling) uses one historical run per configuration at different Git revisions.

The [NCCL comparison](docs/training.md#m0-b200--interconnect-validation) provides context for those runs. On the four-GPU node, automatic selection used Ring at every tested message size. At 32 MiB, forced NVLS delivered 174.6 GB/s against Ring’s 281.8 GB/s. At 2 GiB the gap narrowed to 1.4%. These are FP32 all-reduce measurements. The DDP traces below show how real bucket sizes and launch timing affect overlap.

## What changed training performance?

| Question | Measurement | Interpretation |
|---|---|---|
| How much memory did sharding save? | On four B200s, GPT-1.3B peak allocation fell from [62.78 GB with DDP](runs/M3-003.json) to [46.32 GB with full sharding](runs/M4-005.json) per GPU. | **26.2% less memory** at the same per-rank batch. The throughput difference was small relative to variability seen in the sharding study. |
| Did tensor parallelism help when the model fit on one GPU? | Four-way DDP delivered 288,584 tok/s versus 148,641 with 2-way tensor × 2-way data parallelism. The hybrid used 3.8 GB less per GPU. | DDP was **1.94× faster** in this implementation. [Optimizer kernels and microbatches also differed](docs/m5_tensor_parallel.md), so communication alone cannot explain the gap. |
| Did lower precision always help? | On one B200, FP8 trailed Transformer Engine BF16 at 125M. At 1.3B on four B200s, FP8 reached 343.7–344.1k tok/s versus 293.4–294.0k for TE BF16. | The benefit depended on model size. [Only the internal block projections used Transformer Engine](docs/m6_results.md). |
| Did a profiler-guided change improve throughput? | For compiled GPT-125M at batch 128 on one B200, cuDNN beat Flash in [all three benchmark pairs](experiments/m7/step109/pairs.csv). | Median paired throughput rose **10.55%** and model FLOPs utilization (MFU) rose **3.138 percentage points**. |

### Why the attention change worked

The [GPU traces](experiments/m7/step109/README.md) showed that cuDNN saved **22.13 ms** per step in attention, mostly in backward. Other work and gaps grew by **6.14 ms**. That left **15.99 ms** of net savings, close to the **15.98 ms** median from separate unprofiled runs. The backend check inspected actual forward and backward operations. It caught an earlier run that requested cuDNN but executed Flash.

At smaller batches, fixed costs mattered more. A [four-point fit](experiments/m7/step107/README.md) to compiled GPT-125M step times gave a 3.463 ms intercept. The corresponding trace fit gave 2.715 ms, including 1.144 ms of kernel gaps and 0.841 ms of AdamW. The remaining 0.747 ms difference is unresolved.

At 100 MiB, median paired throughput improved over 25 MiB by **0.828% on [two GPUs](experiments/m7/step113/README.md)** and **1.719% on [four GPUs](experiments/distributed/results/README.md)**. The corresponding gains by median-window timing were +0.012% and −0.177%. We kept 25 MiB as the reference.

## Did FP8 calibration improve learning?

The real-data experiment trained GPT-125M from scratch on FineWeb-Edu. Each run used **4,000 AdamW updates and 65,536,000 training targets**. A common native BF16 evaluator scored 1,402,880 held-out targets every 250 updates. The nine runs reused the same corpus.

On the first backward pass at seed 1337, delayed FP8 scaling produced entirely zero gradients in **24 of 48** internal projection matrices. Replaying the first batch once, discarding its gradients and retaining the scaling state restored a nonzero gradient in every affected matrix.

| Seed | Default FP8 loss | Calibrated FP8 loss | Difference in nats/token |
|---|---:|---:|---:|
| 1337 · initial study | 4.412930 | 4.408206 | −0.004724 |
| 42 · follow-up | 4.398828 | 4.405219 | +0.006391 |
| 2026 · follow-up | 4.409549 | 4.404527 | −0.005022 |

Negative differences favor calibration. The two follow-up seeds disagreed, and all six FP8 runs first reached loss ≤ 4.5 at the same evaluation, step 3,250. **Calibration remains optional.** The first-step improvement was clear in the diagnostic. A consistent convergence advantage remains unproven.

![Calibrated minus default FP8 validation loss at every evaluation for three seeds](experiments/m6/results/seeds.png)

The [five-mode comparison](experiments/m6/README.md) also covers native BF16, TE BF16 and NVFP4 at seed 1337. These short runs test early training behavior. The attention backend comparison above used synthetic data. All convergence runs used Flash.

## Run locally

[CPU checks](https://github.com/Tharun2908/p4-pretrain/actions/workflows/cpu.yml) run on pushes and pull requests. They exercise the model, trainer and data pipeline, then check saved experiment results. See [CI coverage](docs/reproduce.md#continuous-integration) for the GPU and archive boundaries.

From a checkout with Python 3.11, inspect the saved records and test the distributed analysis without CUDA, PyTorch or a dataset download.

```bash
python docs/scaling.py --check
python -B experiments/distributed/check.py
python -B experiments/distributed/verify_results.py
python bench.py --summarize runs/
```

The optional archive replay test skips when the original traces are absent. The summary command prints all 50 records. The seven M0 collective benchmarks report bandwidth in their JSON files, so ignore their token-rate columns.

With PyTorch and NumPy installed, run a small CPU training check. This performs real optimizer updates on synthetic tokens. The dry-run flag suppresses the benchmark record.

```bash
python train.py --model gpt-tiny --device cpu --micro-bs 2 --steps 4 --bench-warmup 2 --log-every 1 --lr-warmup 2 --dry-run
```

See the [reproduction guide](docs/reproduce.md) for environments, dataset preparation, offline replay and GPU launchers.

## Repository layout

The root contains the training and benchmarking entry points and the modules they import. Start with [train.py](train.py) to follow one update or [bench.py](bench.py) to inspect how timing and MFU are recorded.

| Directory | What to look for |
|---|---|
| [data_pipeline/](data_pipeline/) | FineWeb preparation from ingestion to binary shards |
| [tests/](tests/) | CPU tests plus manually launched [distributed](tests/distributed/) and [precision](tests/precision/) GPU probes |
| [experiments/](experiments/) | Study runners, analysis scripts, figures and reproducibility checks |
| [runs/](runs/) and [results/](results/) | Benchmark JSON records and additional precision results |
| [docs/](docs/) | Protocols, results, lab log and [GPU probe commands](docs/reproduce.md#distributed-gpu-probes) |

## Implementation and evidence

| Area | Source and records |
|---|---|
| GPT architecture | [Model](model.py) and [configurations](model_configs.py) with learned positions, pre-LayerNorm blocks, causal scaled dot-product attention, GELU and tied token/output weights. The measured models use 12 layers × width 768 and 24 layers × width 2,048. |
| Interconnect and training · M0–M1 | [NCCL probe](tests/distributed/ddp_smoke.py), [measurements](docs/training.md#m0-b200--interconnect-validation), [training loop](train.py), [benchmark instrumentation](bench.py) and [JSON records](runs/). |
| Data · M2 | [Streaming ingestion, quality rules, exact and approximate deduplication, grouped splits, GPT-2 tokenization and binary sharding](data_pipeline/). The [65k preparation recipe](docs/reproduce.md#prepare-fineweb-edu) lists the stages used for convergence. |
| Distributed training · M3–M5 | [DDP and sharding](train.py), [tensor parallelism](tp_parallel.py), [checkpointing](tp_checkpoint.py), [distributed tests](tests/distributed/) and [failure-injection probes](experiments/m5/). |
| Precision · M6 | [Projection conversion](m6_precision.py), [synthetic benchmarks](docs/m6_results.md), [training records](experiments/m6/records/) and [validation trajectories](experiments/m6/results/all_validation.csv). |
| Profiling · M7 | [Batch-size regression](experiments/m7/step107/README.md), [GPT-1.3B profile results](experiments/m7/step110/README.md), [synchronization](experiments/m7/step112/README.md) and [capture scripts](experiments/m7/runners/README.md). |

## Four-rank correctness and limits

At update 101 of GPT-1.3B, [all 9,036 state comparisons](experiments/distributed/results/README.md) against rank 0 matched within each precision mode. The check covered AdamW counters and moments in TE-BF16, FP8 and NVFP4, plus FP8 scales and amax histories for 96 projections. It covers one endpoint.

Hardware counters were restricted during profiling. Kernel duration alone cannot establish compute or memory saturation. Exact FP8 operand types also remain unverified.

**Data credit.** The convergence study used [HuggingFaceFW/FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), sample-10BT, under ODC-By 1.0. See the [Common Crawl terms](https://commoncrawl.org/terms-of-use). Training text and raw profiler archives are excluded from this repository.
