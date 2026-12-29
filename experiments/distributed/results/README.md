# Four B200s · DDP bucket sizes and precision state

**29 December 2026** · [Measured revision](https://github.com/Tharun2908/p4-pretrain/commit/634d2fb4e5a5d4264e29cdd33ff330b69356a294) · [Protocol and launch commands](../README.md)

**Keep 25 MiB as the reference.** At 100 MiB, GPT-125M processed the most tokens per second by median throughput. Its advantage disappeared when we compared typical ten-step windows. In a separate GPT-1.3B experiment, every recorded AdamW and FP8 scaling tensor matched across ranks at update 101.

Both suites ran on one node with four B200s (NV18 between each pair), Python 3.11.17, PyTorch 2.8.0+cu128 and NCCL 2.27.3. M6 used Transformer Engine 2.19.0. All runs used synthetic inputs, seed 1337 and eager execution. The suites answer different questions and use different model sizes.

## M7 · Did larger buckets improve throughput?

Four rounds each began with a fresh single-GPU reference. The four caps rotated through each position once. GPT-125M used BF16 Flash, 16 sequences of length 1,024 per rank and one microbatch per update. Each timing run excluded startup and 50 warmup steps, then measured 150 updates. All 16 DDP runs passed the 148-parameter replica check.

| Cap (MiB) | Buckets | Median tok/s | MFU | Weak scaling | Paired gain | p50 gain | Wins vs 25 | Windows >40 ms |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 25 | 13 | 1,702,931 | 16.185% | 92.10% | reference | reference | — | 10/60 |
| 50 | 7 | 1,710,409 | 16.256% | 92.89% | +0.092% | +0.358% | 2/4 | 7/60 |
| 100 | 4 | 1,724,300 | 16.389% | 93.82% | +1.719% | −0.177% | 3/4 | 5/60 |
| 250 | 2 | 1,687,000 | 16.034% | 91.79% | −0.201% | −0.224% | 2/4 | 10/60 |

**Both predictions held.** All three median paired gains fell within ±3%. The 100 MiB cap beat 25 MiB in three rounds. It led the full field in rounds 1 and 4. In round 2, 50 MiB led. In round 3, 25 MiB led. Four rounds leave substantial uncertainty about the ranking.

- [Runs](runs.csv) include single-device references of 458,438–462,249 tok/s. [Pairs](pairs.csv) use the same round's single-device throughput for efficiency, computed as four-GPU throughput divided by four times single-GPU throughput. Each GPU processed the same amount of work. The single ran first, so drift could affect the comparison. The [historical M3 measurements](../../../docs/training.md) use separate references.
- [Summary](summary.csv) reports medians of round-level ratios. Throughput gain uses candidate divided by 25 MiB throughput, minus one. The sensitivity check uses 25 MiB p50 divided by candidate p50, minus one. Both are percentages. The p50 statistic describes ten-step averages.
- [Windows](windows.csv) retain cumulative rates rounded by the trainer. Elapsed milliseconds at step *s* are approximately (s − 50) × 65,536 × 1,000 / rate. Difference consecutive values starting at zero and divide by ten. The retrospective 40 ms threshold helps show the impact of slower intervals. Windows within a run share conditions. The cause of the slow intervals is unknown.

The [two-GPU pilot](../../m7/step113/README.md) also gave 100 MiB three wins, with +0.828% throughput and +0.012% by p50. On four GPUs its p50 gain was negative in three rounds. The evidence supports a small cumulative throughput advantage in this sample, with little indication of faster typical windows.

![Paired gains by round and NCCL time outside other kernels by rank](overview.svg)

### What the traces explain

Four separate profiling runs captured steps 51–55 on every rank. [All 520 collective kernels](buckets.csv) were FP32 Ring LL AllReduce. Each rank reduced 497,903,616 bytes per update. The original M0 estimate assumed BF16 gradients. The cap guides bucket construction and individual tensors can exceed it.

| Cap (MiB) | Last bucket (MiB) | Range of overlap by rank | Mean NCCL outside other kernels (ms/update) |
|---:|---:|---:|---:|
| 25 | 150.39 | 73.1–81.5% | 0.657 |
| 50 | 150.39 | 72.6–76.3% | 0.589 |
| 100 | 159.41 | 65.6–70.7% | 0.763 |
| 250 | 222.49 | 25.2–44.5% | 5.832 |

[Each rank's overlap](ranks.csv) divides the NCCL duration concurrent with any other non-NCCL GPU kernel by total NCCL duration. The final bucket had zero such overlap in all 80 rank-step observations. NCCL can still coincide with copies or host work. Waiting can extend kernel residency. These times cannot be subtracted from an unprofiled step to predict speedup.

**Why 250 MiB stands out.** Its mean outside time was 13.171 ms over steps 51–52 and 0.939 ms over steps 53–55. On step 51, the first collective [started 21.128 ms apart](starts.csv) on ranks 2 and 1 and lasted 21.777 and 0.675 ms respectively. The near-coincident finishes are consistent with waiting for a peer. Cross-trace clock alignment and profiler effects limit attribution. All steps are included. The separate timing runs showed a median paired change of only −0.201%.

## M6 · Did the ranks agree at update 101?

GPT-1.3B used eight sequences of length 1,024 per GPU (32,768 tokens per update). Startup performed one update, followed by 20 warmup and 80 measured updates. After timing, the trainer verified 292 identical, finite parameter tensors across all four ranks in each mode. We then compared the shape, dtype and SHA-256 digest of every captured state tensor with rank 0 within that mode.

| Mode | AdamW per rank | FP8 metadata per rank | Comparisons against rank 0 | Differences |
|---|---:|---:|---:|---:|
| TE-BF16 | 876 | — | 2,628 | 0 |
| FP8 delayed scaling | 876 | 384 | 3,780 | 0 |
| NVFP4 | 876 | — | 2,628 | 0 |

All 3,504 AdamW counters recorded 101. First and second moments also agreed. For each of 96 FP8 projections the WORLD-reduced forward and backward scales had shapes [3] and [2], with amax histories [16, 3] and [16, 2]. The capture checked finiteness, positive scales and a positive entry in each history.

The result supports the predicted endpoint agreement. Intermediate states, NVFP4 local quantization metadata, exact GEMM operand types and cross-precision numerical equivalence are outside this check. See [held-out loss](../../m6/README.md) and [precision throughput](../../../docs/m6_results.md) for separate experiments.

## Verify the evidence

From the repository root, run the first command with Python 3.11+. The second requires both original, checksum-pinned archives in the supplied directory.

```bash
python -B experiments/distributed/verify_results.py
python -B experiments/distributed/verify_results.py --archives /path/to/archives
```

The public check recomputes paired gains, scaling, window counts, bucket coverage, per-rank overlap and the figure. It checks [state group digests](states.csv) across ranks. Each group hashes the sorted compact JSON map of tensor names to shape, dtype and digest. Raw traces, per-tensor records and cluster logs stay outside Git.

Archive replay uses [the original analyzer](../analysis.py) in a temporary directory, validates the configuration and replica logs, compares all 12 state files, then checks the published tables. Use an up-to-date Python 3.11 with tar extraction filters or newer. The [verification script](../verify_results.py) pins SHA-256 for `m7-four-b200-v2.tar.gz` and `m6-four-b200-state.tar.gz`. Add `--write` to rebuild the tables and figure with Python 3.11. Float summation can differ slightly on later Python versions.
