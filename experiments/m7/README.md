# M7 · B200 training performance and DDP overlap

Base revision [759f9c0](https://github.com/Tharun2908/p4-pretrain/commit/759f9c05e6e10741ef3fb5fabd0653e333f91512). Synthetic data, context length 1024. The single-GPU backend benchmarks and two-GPU DDP diagnostics use different execution modes. The [four-GPU follow-up](../distributed/results/README.md) used revision 634d2fb. Hardware counters were restricted.

## Decisions

* **Compiled GPT-125M, batch 128.** cuDNN improved median paired throughput by 10.55% over Flash across three pairs and added 3.138 MFU percentage points. The profiles show 22.13 ms less attention work and 6.14 ms more time elsewhere. The net 15.99 ms saving agrees with 15.98 ms in the benchmark. The [M6 convergence runs](../m6/README.md) used Flash throughout. Real-data backend comparison remains open.
* **Compiled GPT-1.3B, batch 16.** Attention time fell 57.57%. GEMM accounted for 59.27% of the optimized step. Pre-profile throughput improved 8.19% in one comparison. Retain the separate M1 result of 7.41%.
* **Fixed overhead.** The M7 fit gives 2.715 ms and 1.272 µs/token. The M1 intercept was 3.463 ms. Roughly 0.747 ms remains unattributed. The synchronization comparison had mixed signs across three pairs.
* **Eager GPT-125M DDP, batch 16 per GPU.** Keep 25 MiB as the baseline. In the two-rank pilot the leading 100 MiB configuration had a 0.828% median paired gain over four rounds, falling to 0.012% for a secondary comparison of typical window durations.

![Overlap by rank and separate unprofiled paired throughput results](ddp.png)

## Step 114 · Why the overlap percentage can mislead

One five-step trace per cap and rank, with all 260 FP32 NCCL kernel records matched to the rebuilt layouts from the 16 unprofiled runs. The 130 paired collectives carried 497,903,616 bytes per step per rank. Each rank used the same layout for a given cap. Every capture passed replica verification. The observed NCCL kernel name indicated Ring LL across all caps.

| MiB | Buckets | Compute overlap R0 / R1 | NCCL ms | Outside compute ms | Final collective ms | First-to-last launch span ms |
|---:|---:|---:|---:|---:|---:|---:|
|25|13|79.74% / 69.85%|2.3635|0.5463|0.4043|18.50|
|50|7|66.09% / 71.33%|1.3732|0.4244|0.3695|16.89|
|100|4|68.74% / 64.21%|1.4798|0.4859|0.4345|14.32|
|250|2|50.36% / 50.93%|1.0920|0.5387|0.5013|5.37|

Times are per-step averages across ranks. Launch span uses the start timestamps of the first and last NCCL GPU kernels. It does not measure CPU launch overhead. Rank percentages use the intersection with the union of other GPU kernel intervals divided by NCCL duration. The broader metric adds copies and memsets. The final collective never intersected compute kernels across the 40 rank-step observations, but did overlap copies. At 250 MiB its mean duration was 0.501 ms and 0.338 ms overlapped copies.

At 25 MiB, rank 0 started collectives about 144 µs earlier at the median. In the earlier Step 112 capture rank 1 started earlier. Start differences can include timestamp skew. NCCL duration can include peer waiting. Consequently the higher overlap fraction can also reflect longer NCCL residency. Concurrent kernels can contend for resources. Time outside kernels is not a causal estimate of lost throughput. The profile and throughput runs were separate. These results do not establish which cap is best on four GPUs.

## Evidence and scope

- [Four-point fit and component costs](step107/README.md) cover batches 16–128. AdamW and clipping contribute 0.841 and 0.374 ms to the M7 intercept. Kernel gaps contribute 1.144 ms. These are fitted components.
- [Three backend pairs](step109/README.md) and [the 1.3B profile](step110/README.md) separate benchmark timing from trace timing. The cluster restricted performance counters. Kernel shares cannot identify hardware saturation.
- [Synchronization and initial DDP profile](step112/README.md) and [the bucket sweep](step113/README.md) document separate controls. See [rank-level overlap](step114/ranks.csv) for the comparison above.

The M0 hypothesis assumed roughly 250 MB of BF16 gradients. The measured setup reduced FP32 gradients totaling 497,903,616 bytes per rank. At four ranks, 100 MiB beat 25 MiB in three of four rounds. Its median paired gain was +1.719% by throughput and −0.177% by p50 timing. The [four-rank study](../distributed/results/README.md) reports matched scaling and separate profiles.

## Collect new measurements

See the [capture guide](runners/README.md) for the reconstructed warm profiler, paired backend and synchronization benchmarks, two-rank DDP experiments and isolated analysis of new inputs.

## Reproduce from archived inputs

The commands below regenerate tracked outputs. See the [temporary-copy workflow](../../docs/reproduce.md#check-the-saved-evidence) to preserve the published files.

Run `bash reproduce.sh "$D"` from this directory on Linux. It validates [all twelve input hashes](SHA256SUMS) before executing the commands below. To redraw only the overlap figure from the committed tables, run `python chart.py`.

Use Python 3.10+ and matplotlib. Keep assertions enabled. From this directory set D to the directory containing the original traces and archives. The step directories contain the analysis programs and their generated results. Raw traces and cluster logs are excluded.

```bash
set -e
python step107/analyze.py "$D" --out step107/results
python step109/compare.py "$D"
python step110/profile110.py "$D"
python step112/analyze.py "$D"
python step113/analyze.py "$D/m7-sweep.tar.gz"
python step114/overlap.py "$D/m7-overlap.tar.gz" "$D/m7-sweep.tar.gz"
python chart.py
```

Step 114 produces per-bucket rows, per-rank summaries, and same-host timing differences in microseconds. The earlier profiling script's step-60 warmup print was invalid. The new comparison uses fresh traces for all four caps. See each step's notes for input conventions. Step 109 covers the Step 108 benchmark, and Step 112 also covers the Step 111 synchronization comparison.

See the [December 29 four-B200 results](../distributed/results/README.md) and [launcher](../distributed/README.md) for the separate distributed validation.
