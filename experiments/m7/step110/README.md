# M7 · GPT-1.3B profiling on B200

Compiled BF16, synthetic data, batch 16, context 1024, accumulation 1. Both traces have 20 steps with 480 calls per attention category. Run Python 3.10+ with assertions enabled.

```bash
python profile110.py /workspace/p4/diagnostics
```

The two required files are m7-1.3b-flash-b16-warm.json and m7-1.3b-cudnn-b16-warm.json. The script includes earlier 125M profiles in shares.csv when present. It measures the complete M7/window, checks single-stream execution and divides summed durations by 20. Attention uses kernel names. AdamW and clipping use kernel durations within their GPU annotations. Fused operations are assigned once. Gaps include window edges. Subtotals overlap detail rows.

| Measurement | Flash | cuDNN |
|---|---:|---:|
| Steps 51–100, tokens/s from console | 106,055 | 114,743 |
| Steps 51–100, MFU | 39.94% | 43.21% |
| Profile steps 101–120, ms/step | 157.065 | 143.158 |
| Attention ms/step | 27.369 | 11.613 |
| GEMM share | 53.49% | 59.27% |

The pre-profile throughput gain is 8.19%. The profile window implies 9.71% higher throughput. Retain the original M1 benchmark gain of 7.41% as a separate measurement. One capture per backend gives no repeatability estimate. The main backward kernel saves 11.450 of the 15.756 ms attention saving. Other work takes 1.849 ms longer, giving a net 13.907 ms saving. The cause of the residual is unresolved. The 125M and 1.3B Flash runs at batch 16 show GEMM shares of 36.32% and 53.49%. Multiple architecture dimensions vary together. These profiles cannot establish hardware saturation or training quality.
