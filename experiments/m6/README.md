# M6 · GPT-125M precision and convergence on FineWeb-Edu

**Keep calibration optional.** One extra forward/backward pass restored first-step gradient signals in 24 projection matrices in the seed 1337 diagnostic. The follow-up found no consistent final-loss or time-to-quality benefit across seeds. Retain the standard delayed-scaling baseline for benchmark comparisons and record calibration explicitly when used.

## Paired follow-up

The original five runs motivated four additional runs. The [follow-up protocol](records/seed-42/protocol.json) predicted a lower final loss for calibrated FP8 in both new seeds. **That prediction failed.** Each seed changes both model initialization and block order. The two arms within each pair match on both hashes, initial validation loss, data and learning-rate schedule. Seed 42 ran calibrated first and 2026 ran default first.

| Seed | Default loss | Calibrated loss | Calibrated − default | Lower at post-start checks | Above clip, default / calibrated | Wall seconds to 4.5, default / calibrated |
|---|---:|---:|---:|---:|---:|---:|
| 1337 (initial) | 4.412930 | 4.408206 | −0.004724 | 16/16 | 107 / 98 | 130.90 / 132.78 |
| 42 | 4.398828 | 4.405219 | +0.006391 | 1/16 | 101 / 104 | 133.60 / 135.60 |
| 2026 | 4.409549 | 4.404527 | −0.005022 | 10/16 | 104 / 93 | 131.16 / 132.15 |

![Paired loss difference over all measured steps](results/seeds.png)

The **two new seeds averaged +0.000685 nats/token** at step 4,000. Pooling all three gives −0.001118 with a sample standard deviation of 0.006505 across paired differences. The pooled figure includes the seed that motivated this experiment. Three pairs do not establish superiority or equivalence. The 16 checks within a run are correlated.

Seed 42 favored calibration at step 250 only. Seed 2026 switched direction several times before favoring calibration from step 2,750 onward. All six FP8 runs first reached loss ≤ 4.5 at step 3,250. Calibrated runs took about 1.0–2.0 seconds longer to that observation. The measured calibration pass itself took 0.142–0.170 seconds. Wall-time differences also include training and evaluation variability.

Across nine full runs the records contain 36,000 updates and 589,824,000 training targets, with another 49,152 replayed for calibration without updates. The totals count repeated use of the corpus. The first-step probes cover seed 1337 only. Native BF16, TE-BF16 and NVFP4 were also measured only on that seed.

## Original five-arm comparison · seed 1337

**One calibration pass restored first-step gradients in 24 projection matrices.** On seed 1337 calibrated FP8 had lower validation loss than default FP8 at all 16 post-start evaluations. The gap peaked at 0.020004 nats/token at step 1,250 and narrowed to 0.004724 by step 4,000. The two configurations first reached 4.5 at the same measured step. This single trajectory cannot establish a typical advantage across seeds.

### Experiment

P4 revision `759f9c05e6e10741ef3fb5fabd0653e333f91512`, one B200, PyTorch 2.8.0+cu128, Transformer Engine 2.19.0. All runs start with matching weights and training order. FineWeb-Edu sample-10BT revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` supplied the first 65,000 nonempty documents. The preparation logs report 5 exact and 10 near duplicates removed, 63,685 train and 1,300 validation documents. Source credit goes to HuggingFaceFW/FineWeb-Edu (ODC-By 1.0). No training text is included.

Each run used 4,000 AdamW updates of 16 × 1,024 targets (65,536,000 total), 200 warmup steps, peak LR 0.0006, cosine decay to 0.00006, weight decay 0.1 and norm clipping at 1. All arms used a separate native BF16 Flash evaluator on the same 1,402,880 validation targets every 250 steps. TE applies to the 48 internal projections. FP8 uses HYBRID delayed scaling with 16-entry amax history. Calibrated FP8 first processes the initial batch once more, discards the gradients and retains scaling state. The trainer checks unchanged parameters and empty optimizer state before the first update.

### Outcomes

| Mode | Final loss | PPL | Train tok/s | Raw norm > 1 in warmup / later | First observed loss ≤ 4.5, step / wall s |
|---|---:|---:|---:|---:|---:|
| TE-BF16 | 4.410895 | 82.34 | 456,705 | 81 / 17 | 3,250 / 131.05 |
| FP8 | 4.412930 | 82.51 | 457,125 | 80 / 27 | 3,250 / 130.90 |
| FP8 calibrated | 4.408206 | 82.12 | 452,624 | 76 / 22 | 3,250 / 132.78 |
| BF16 | 4.409082 | 82.19 | 451,408 | 80 / 20 | 3,250 / 131.90 |
| NVFP4 | 4.442868 | 85.02 | 375,050 | 84 / 19 | 3,500 / 169.36 |

![Loss curves, paired differences and clipping](results/convergence.png)

The primary prediction in [the recorded protocol](records/full/protocol.json) was supported. The absolute final FP8 difference was below 0.02. The secondary prediction failed. At step 250 the calibrated loss was lower but farther from TE-BF16 (absolute gap 0.003261 versus 0.000135). The mean signed difference over 16 correlated evaluations was −0.009476. These measurements do not support independent-sample inference or equivalence.

Validation loss fell at every measured interval in all five runs. Above-threshold counts were concentrated in warmup, ranging from 76–84 of 200 early steps and 17–27 of 3,800 later steps. Peak raw norms after warmup were 1.91–2.50. The 10-step records contain exact threshold counts and interval maxima, so individual spike steps cannot be recovered. NVFP4 finished 0.031972 nats/token above TE-BF16 with 17.9% lower training throughput in this setup.

The 4.5 target and other thresholds are exploratory. First observed crossing times include validation from step zero and calibration if present. Resolution is 250 updates. Training throughput excludes validation and calibration and includes startup and numerical checks. The extra 16,384-token calibration pass took 0.168 s (0.116% of training time). Total time through final validation was 162.98 s versus 160.68 s for default FP8. Single runs in fixed order cannot isolate timing noise. Peak allocation includes the evaluator.

## First-update diagnostics

![Cosine similarity across 48 projections](results/matrices.png)

In the 200-step warmup diagnostic, default FP8 yielded zero gradients in all 12 QKV and 12 MLP expansion weights. Its full set of per-matrix gradient statistics exactly matches the discarded pass. After calibration, all 48 gradient matrices had nonzero norms. Across flattened projections, gradient cosine rose from 0.2896 to 0.9848, relative L2 error fell from 0.9797 to 0.1802, update cosine rose from 0.1342 to 0.9338 and update norm ratio changed from 0.6537 to 1.0002. All five diagnostic criteria passed. The weakest calibrated QKV gradient cosine was 0.868 in block 0. Weight decay can move weights even when their gradient is zero. The pattern is consistent with initial FP8 underflow, though internal operand values were not traced.

The separate two-step warmup smoke test measured native BF16 gradient/update cosines of 0.999999/0.999848 and NVFP4 of 0.953874/0.770624. Repeating FP8 backward on frozen weights gave gradient cosine 0.984784. Both diagnostics evaluate only 33 blocks. Keep these separate from full validation. Blank matrix cosines denote undefined values.

## Reproduce the analysis

From the repository root, run `python experiments/m6/analyze.py` with Python 3.11+, NumPy and Matplotlib. The script checks the archived protocol and runner hashes recorded in the configs, matching starts and schedules, complete validation coverage, finite values and clipping counts. It regenerates the charts and [all nine summaries](results/all_runs.csv), [153 validation observations](results/all_validation.csv), [paired losses](results/all_pairs.csv) and [projection measurements](results/matrices.csv). The 3,600 training intervals are in each arm’s `metrics.jsonl`. No GPU or raw text is needed.

## Replicate on one B200

Start with the [environment and 65k data recipe](../../docs/reproduce.md#prepare-fineweb-edu). It includes source and token checksums.

The [replication launcher](run.py) combines the original two launchers, uses environment variables for paths and omits cluster-specific transfer commands. Its hash differs from the original hashes recorded in the protocols. It expects Linux, the recorded software versions and an existing dataset directory with `tokens/train.bin` and `tokens/val.bin` matching the hashes in [the protocol](records/full/protocol.json). Keep the runner outside a clean worktree of the measured revision. For example, from this branch in an activated environment with those variables set to absolute paths, run

```bash
runner="$PWD/experiments/m6/run.py"
python "$runner" --test-data-only
git worktree add --detach ../p4-measured 759f9c05e6e10741ef3fb5fabd0653e333f91512
cd ../p4-measured
CUDA_VISIBLE_DEVICES=0 python -B -u "$runner"
```

Set `P4_M6_DATA` to the dataset directory and `P4_M6_OUTPUT` to a separate writable directory before launching. The suite runs the initial five modes followed by two FP8 pairs. Resume with the printed command from the same measured checkout and environment. Completed arms are verified and reused. Interrupted arms restart at step zero. The archived results remain separate from any new output.

## Replicate first-step diagnostics

Use the same measured checkout, token files and Transformer Engine environment as the full suite. From the repository root set the two absolute paths below, then enter the clean measured worktree created above. The dataset directory must contain the two verified files in its tokens subdirectory.

```bash
export P4_M6_DATA="/absolute/path/to/dataset"
export P4_M6_OUTPUT="/absolute/path/to/separate/results"
M6="$PWD/experiments/m6"
cd ../p4-measured
CUDA_VISIBLE_DEVICES=0 python -B "$M6/m6_gpu_check.py"
CUDA_VISIBLE_DEVICES=0 python -B "$M6/m6_calibration.py"
```

The [smoke suite](m6_gpu_check.py) compares TE-BF16, delayed FP8, native BF16 and NVFP4 with two warmup updates. A fifth process replays FP8 backward on the same batch with frozen weights. The [calibration suite](m6_calibration.py) compares TE-BF16, default FP8 and calibrated FP8 over the first ten updates of the 4,000-step schedule. Both use seed 1337 and 33 validation blocks. Each suite writes its own directory and compressed archive.

The [shared probe](diagnostics.py) measures 48 projection gradients before clipping and weight changes after AdamW. TE-BF16 reference tensors are temporary and require at least 2 GiB free. Undefined cosine is stored as null. The shared trainer replaces the original generated diagnostic copies. The published records retain their original source hashes. A successful rerun verifies execution and input matching. Inspect the new numerical results separately.

See the [December 29 four-B200 results](../distributed/results/README.md) and [launcher](../distributed/README.md) for the separate distributed validation.
