# M7 · GPT-125M profiling on one B200

**Decision.** Test cuDNN attention against Flash at batch 128. Flash takes 45.27 ms of 170.20 ms. The main Flash backward loop alone costs 30.72 ms. An attention backend change can target both directions without changing the model or optimizer. Verify dispatch and training behavior before adopting it.

![Four-point profile](results/overview.png)

## Reproduction

Use Python 3.10+ and matplotlib. Run from this directory with assertions enabled.

```bash
python analyze.py /workspace/p4/diagnostics --out results
```

Inputs are the four m7-125m-compiled-b{16,32,64,128}-warm.json files. Raw traces stay outside Git. See [the M1 lab log](https://github.com/Tharun2908/p4-pretrain/blob/759f9c05e6e10741ef3fb5fabd0653e333f91512/docs/p4_lab_log.md) for the M1-006 through M1-009 cumulative rates. The M7 protocol assumes the same 1,024-token context, BF16, compiled Flash, synthetic data and one micro-batch per optimizer step. Each trace contains one warm window of 20 steps. M1 measured 150 steps per run.

| Batch | M1 mean ms | M7 window ms/step | M7 change |
|---:|---:|---:|---:|
|16|23.859|23.920|+0.26%|
|32|45.261|45.340|+0.17%|
|64|86.557|84.050|−2.90%|
|128|169.292|170.203|+0.54%|

## What explains the intercept?

OLS on tokens per step gives M1 3.463 ms + 1.26594 µs/token and M7 2.715 ms + 1.27218 µs/token. The slope changes by 0.49%. Only the M7 intercept has a measured component breakdown. Its fitted contributions are 1.144 ms between kernels, 0.841 AdamW, 0.374 clipping, 0.417 forward, −0.222 backward region, 0.161 at window edges and 0.001 setup. Negative intercepts reflect extrapolation. The 0.747 ms M1–M7 difference remains unattributed. Excluding one batch at a time gives 2.019–4.565 ms. These are sensitivity checks, not confidence limits.

The GPU step and backward annotations truncate work. Use M7/window wall duration divided by 20. Partition single-stream kernel time using validated forward, clip and AdamW anchors. The intervening backward region includes scalar bookkeeping. Count elapsed gaps separately. The profiler cannot tell how much gap time could be eliminated. Host zero_grad averages 0.135 ms at B128 and can overlap GPU work. The 247.397 ms device sync at the end of B128 waits for outstanding GPU work already in the window. Adding it again would double count. The second sync starts after the window.

The phase and family views in results/fits.csv each sum to M7 independently. Kernel names determine the family, with fused operations assigned once. LayerNorm includes fused residual and cast work. Loss includes log-softmax and NLL kernels. Output projection remains in GEMM. results/kernels.csv gives direct per-token costs by batch. results/checks.json contains hashes, counts and timing diagnostics. Hardware counters are needed to distinguish memory bandwidth, compute and other limits. Elapsed time alone cannot establish saturation.

## Ranked opportunities at batch 128

Assuming 15% less time across each listed family, all else fixed, the predicted throughput gain is 1/(1 − 0.15 × share) − 1. Each row is an independent scenario. Actual interventions may affect only a subset.

| Rank | Target | ms | Scenario gain | Experiment |
|---:|---|---:|---:|---|
|1|GEMM|67.26|6.30%|Compare compiler autotuning with default and verify kernel selection|
|2|Flash|45.27|4.16%|Change only the SDPA backend|
|3|LayerNorm-containing kernels|16.87|1.51%|Inspect fused backward and residual traffic|
|4|Loss|15.13|1.35%|Evaluate fused cross-entropy and check gradients|
|5|GELU|12.34|1.10%|Investigate MLP epilogue fusion with equivalent GELU|

## Original Step 108 prediction

Working prediction before measurement is +5% median paired throughput for cuDNN, equivalent to about 1.47 MFU percentage points if Flash reproduces 29.43%. This requires about 17.9% lower attention time if nothing else changes. The 1.3B M1 result had a different head dimension. The B128 choice emphasizes token-scaled costs. A fixed-overhead experiment would be more sensitive at B16.

From a clean checkout with the P4 environment activated, use one idle B200 and run the script from outside the checkout or after committing it.

```bash
CUDA_VISIBLE_DEVICES=0 bash experiments/m7/step107/m7_pair.sh
```

The runner records its prediction before training, uses the repository backend guard and separate cache directories, and writes six fresh measured records outside the checkout. Compare all three pairs, signs and spread. Inspect finite losses and backend evidence in logs. A speedup does not establish numerical equivalence or real-data convergence. See the [completed paired measurements](../step109/README.md).
