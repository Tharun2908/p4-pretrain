# M7 · Two-B200 bucket capacity sweep

Run `python analyze.py m7-sweep.tar.gz` with assertions enabled. Inputs are the 16 diagnostics at commit 759f9c0, GPT-125M eager BF16 Flash DDP, synthetic sequences, micro-batch 16 per GPU, 32,768 tokens per step. Each run used 50 warmup and 150 measured steps. The cap varied outside the repository config in the diagnostic DDP constructor. The archive's training script also checked the actual cap and both ranks' rebuilt bucket sizes. All 16 replica checks passed. Replica equality within runs does not establish convergence across runs.

| Cap (MiB) | Buckets | Last (MiB) | Median tok/s | Paired median vs 25 | Wins |
|---:|---:|---:|---:|---:|---:|
|25|13|150.39|872,005|baseline|–|
|50|7|150.39|869,482|−0.043%|2/4|
|100|4|159.41|879,312|+0.828%|3/4|
|250|2|222.49|873,832|−0.040%|2/4|

Each cap retained 497,903,616 bytes per step. All median paired effects fell within the predicted ±3%. The [four-GPU repeat](../../distributed/results/README.md) retained all four caps and the 25 MiB reference. Four rounds cannot establish a portable winner.

## Sensitivity

For each round, divide candidate throughput by baseline throughput, subtract 1, then take the median across rounds. This differs from dividing two medians. A secondary comparison uses baseline p50 window duration divided by candidate p50 duration. At 100 MiB the paired median gain falls to +0.012%. The first two 25 MiB runs had slow windows ending at steps 190 and 200 respectively. The other two paired gains at 100 MiB were −0.224% and +0.176%. No runs were excluded. The reason for slow windows is unknown.

The CSV files contain all runs, summary statistics, actual layouts, and approximate window means. Window means come from differencing cumulative elapsed times reconstructed from rounded console throughput. A retrospective 40 ms threshold highlights slow windows. Each cap has 60 windows clustered in four runs. Windows are not independent repeats. The sweep has no communication traces.
