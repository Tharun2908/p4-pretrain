# Step 131 · Single-node B200 validation

The [December 29 results](results/README.md) cover 24 M7 cases and three M6 state checks on four B200s. No GPU is required to check this package. Run commands from the repository root with Python 3.11 or newer.

```bash
python -B experiments/distributed/check.py
python -B experiments/distributed/verify_results.py
# Optional archive replay, with m7-overlap.tar.gz and m7-sweep.tar.gz in D
python -B experiments/distributed/check.py "$D"
```

The portable tests compile all generated trainers and exercise four-rank failure cases with synthetic records. The optional test compares 16 real benchmark records and eight real rank traces against the previous two-rank results. Neither executes CUDA or Transformer Engine.

## Run on the pod

Use a clean Linux checkout with the full history through this commit, Git, nvidia-smi, free GPUs and external persistent storage. The launcher checks the five training sources against 759f9c0 and generates private trainer copies. It requires PyTorch 2.8.0+cu128. Confirm the pod has the new commit before allocating time. Use one suite at a time with the same output parent. Use --world 2 only for a pilot.

```bash
cd /workspace/p4/p4-pretrain
source /workspace/p4/p4env.sh
git status -sb
nvidia-smi
df -h /workspace
python -B experiments/distributed/launch.py --suite m7 --world 4 --output /workspace/p4/diagnostics/step131
```

After M7 finishes, use a separate shell for M6 with the site's TE 2.19.0 environment and CUDA library paths.

```bash
cd /workspace/p4/p4-pretrain
source /workspace/p4/m6env.sh
python -c 'import torch, transformer_engine.pytorch'
python -B experiments/distributed/launch.py --suite m6 --world 4 --output /workspace/p4/diagnostics/step131
```

The command returns after spawning a detached worker. Save the printed directory as JOB. A successful launch does not imply a successful experiment. The worker records the plan, prediction, commands, environment and script hashes before training. Each attempt has a run.log. A terminal disconnect can leave the worker running. Pod termination stops it.

```bash
cat "$JOB/status.json"
tail -30 "$JOB/progress.log"
# Only after the worker stops, from the same checkout and environment
python -B experiments/distributed/launch.py --resume "$JOB"
# Recompute the summaries on a disposable copy of a completed job
python -B experiments/distributed/analysis.py "$JOB"
```

Resume verifies finished cases and restarts the interrupted case from scratch. Hardware inventory, Git revision, script hashes and recorded environment must match. Use a fresh series for changed hardware. Failed attempt directories stay on the volume. A completed archive sits next to JOB, excludes failed attempts and mutable progress logs, and includes verdict.json. Verify its SHA256 against status.json after transfer. Review topology, UUIDs, paths and raw trace metadata before sharing. A state_mismatch verdict retains the diagnostic archive. Missing or invalid evidence fails the suite.

## M7 · Throughput and overlap

Each of four rounds starts with one fresh single-device reference. Four fresh DDP jobs follow in balanced order (MiB).

| Round | First | Second | Third | Fourth |
|---|---:|---:|---:|---:|
| 1 | 25 | 50 | 250 | 100 |
| 2 | 50 | 100 | 25 | 250 |
| 3 | 100 | 250 | 50 | 25 |
| 4 | 250 | 25 | 100 | 50 |

GPT-125M, eager BF16 Flash, synthetic data, seed 1337, context 1024, batch 16 per rank, accumulation 1. Four ranks process 65,536 tokens per update. Step zero is startup, followed by 50 warmup and 150 measured steps. Keep all rounds. The primary statistic is the median of 100 × (candidate throughput / same-round 25 MiB throughput − 1). Predict all three absolute median gains at most 3%, with 100 MiB beating 25 MiB in at least three rounds. This is descriptive. A small effect does not establish equivalence.

runs.csv includes throughput, MFU and p50/p95 of ten-step window averages. pairs.csv includes reciprocal p50 sensitivity and weak-scaling efficiency (distributed throughput divided by world size times same-round single throughput). summary.csv reports medians and wins. The single-device reference always runs first, so thermal drift remains possible.

Four separate jobs capture steps 51–55 on every rank. Each trace must show five repeats of the rebuilt FP32 bucket sequence, one ordered NCCL AllReduce kernel per bucket. Different kernel decompositions require review. buckets.csv preserves raw kernel names including any observable algorithm suffix. Leave the algorithm unknown if the name is ambiguous. ranks.csv shows per-step averages, including the final collective. Overlap is the intersection with the union of non-NCCL kernels on the same rank. Time outside those kernels can include copies, waiting and host work. It does not directly measure the critical path. overview.svg shows every paired gain and every rank. Profile timings are excluded from throughput summaries.

## M6 · Distributed state agreement

GPT-1.3B, eager TE BF16, delayed-scaling FP8 and NVFP4 in separate jobs. Use synthetic batches of eight sequences per GPU, length 1024, seed 1337, automatic attention dispatch and one optimizer update per batch. After startup plus 20 warmup and 80 measured updates, expect identical parameters, AdamW counters (101), first and second moments for all 292 parameters across ranks. Expect bitwise agreement on FP8 WORLD-reduced forward and backward scales and 16-row amax histories for all 96 converted projections.

After the trainer's parameter check, capture finite tensor digests, shapes and dtypes outside timing. state_comparison.json lists differences against rank zero for 876 AdamW tensors plus 384 additional FP8 tensors in that mode. This endpoint check excludes rank-local randomness, NVFP4 local quantization metadata and intermediate states. It cannot establish exact hardware operand types or convergence.
