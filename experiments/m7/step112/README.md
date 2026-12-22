# M7 · Two B200s, eager GPT-125M, Flash BF16, batch 16 per rank

Run python analyze.py /path/to/archives with Python 3.10+ and assertions enabled. Supply m7-ddp25.tar.gz and m7-sync-results.tar.gz. The script reads JSON directly and produces summary.csv, buckets.csv and sync.csv. The summary uses ms per step. Bucket rows use microseconds. The synchronization comparison is a separate single-GPU experiment.

Both ranks completed five steps with 13 FP32 all-reduces per step. Every message matched the recorded rebuilt bucket sizes in order. The 25 MiB target yielded 12 buckets near 27 MiB and a final 150.39 MiB bucket. The tied token embedding alone is 147.375 MiB. The trace gives message sizes but does not map every parameter to a bucket.

Intersect each rank's NCCL intervals with the union of its other GPU kernels. Divide summed intersection by summed NCCL duration. Results are 68.50% and 79.17%. The broader metric adds GPU memcpy and memset intervals and reaches 85.69% and 90.29%. The final all-reduce overlaps copies but no non-NCCL kernels. These are temporal overlaps. NCCL can include waiting and concurrent kernels can contend for resources. Neither metric measures causal slowdown or recoverable time. Same-host timestamps suggest rank 1 launched earlier with similar end times. Independent trace clocks can add skew.

The diagnostic timer reset after step 55 caused the step 60 warmup print to divide five steps by ten. Exclude it. The next ten steps are a short sanity check. Use separate unprofiled runs to compare throughput. All 148 parameter tensors passed the replica check.

The synchronization comparison yielded +0.811% median and +0.079% mean paired throughput. The third pair reversed direction. Keep all three pairs. No consistent gain established.
