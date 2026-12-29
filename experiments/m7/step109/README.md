# M7 · GPT-125M attention backend comparison

On one B200 at commit 759f9c0, switching compiled BF16 SDPA from Flash to cuDNN improved median paired throughput by **10.55%** against a +5% prediction. MFU increased by **3.138 percentage points**. All three pairs favored cuDNN. This result applies to synthetic sequences of length 1024, micro-batch 128, gradient accumulation 1, seed 1337, PyTorch 2.8.0+cu128. Each benchmark had 50 warmup and 150 measured steps. Peak memory rounded to 85.6 GB for both. One cuDNN record was 0.006 GB higher. Final losses varied within and across backends. A real-data comparison of these two attention backends remains open.

| Mean ms per profiled step | Flash | cuDNN | Saved |
|---|---:|---:|---:|
| Attention forward | 11.354 | 6.066 | 5.288 |
| Attention backward including helpers | 33.916 | 17.077 | 16.839 |
| **Attention total** | **45.270** | **23.143** | **22.127** |
| Outside attention including gaps | 124.932 | 131.070 | −6.138 |
| **Whole window per step** | **170.203** | **154.213** | **15.990** |

The main backward kernel alone dropped from 30.721 to 14.267 ms. GEMM took 3.011 ms longer in the cuDNN capture. There is only one 20-step trace per backend, so this offset may reflect run conditions or other changes. Causation is unresolved. The separate paired benchmark median was 15.982 ms saved. Throughput gain and time reduction use different denominators.

## Reproduce

Run Python 3.10+ with assertions enabled from this directory. The script writes both CSVs beside itself.

```bash
python compare.py /workspace/p4/diagnostics
```

Required inputs are m7-125m-compiled-b128-warm.json, m7-125m-cudnn-b128-warm.json and m7-125m-paired-results.tar.gz. Keep these raw inputs outside the public repo. The script reads JSON members directly without extracting the archive. It checks matching config except backend, clean environment, dispatch, single-stream execution, window coverage and 240 calls per attention kernel category per trace. Attention is the sum of the four named kernel categories. The residual includes all other kernels and timing gaps. Fused loss names take priority over LayerNorm, matching Step 107. Subtotals overlap detail rows. Timing is based on M7/window because GPU step annotations truncate backward work. Treat profile.csv as diagnostic and pairs.csv as the benchmark.
