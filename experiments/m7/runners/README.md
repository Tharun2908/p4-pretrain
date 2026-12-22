# Capture M7 inputs

The four synchronization and DDP launchers adapt the saved experiment scripts.
The single-device profiler is reconstructed from the measured trainer and
the markers in seven archived traces. It covers the warm measurements used
by the analysis. It does not attempt to replay the discarded early capture.
The first 25 MiB diagnostic now leaves the warmup timer intact through step
60. Use the separate unprofiled sweep for performance comparisons.

## Setup

Use Linux with Bash, GNU coreutils, Git, Python 3.11, NumPy, Matplotlib,
PyTorch 2.8.0+cu128, CUDA profiling support and B200 GPUs. Two-rank runs
also use torchrun and NCCL. Keep assertions enabled. Start at the repository
root with the training environment active. Use an external directory on a
filesystem with hard links. The setup creates a detached worktree once.
Reuse it if already created for M6.

```bash
export M7="$PWD/experiments/m7"
export M7_ROOT="$(mktemp -d "$HOME/p4-m7-XXXXXXXX")"
echo "$M7_ROOT"
git worktree add --detach ../p4-measured 759f9c05e6e10741ef3fb5fabd0653e333f91512
cd ../p4-measured
```

All commands below use the measured checkout as their working directory.
Across sessions restore the absolute paths for M7 and M7_ROOT. Keep the
outputs outside Git. Set M7_CACHE to override the default per-backend
Inductor caches under M7_ROOT. Set CUDA_VISIBLE_DEVICES per command to
match your allocation if the local ordinals differ.

## One B200

```bash
CUDA_VISIBLE_DEVICES=0 python -B "$M7/runners/m7_profile_warm.py"
CUDA_VISIBLE_DEVICES=0 bash "$M7/step107/m7_pair.sh"
CUDA_VISIBLE_DEVICES=0 bash "$M7/runners/m7_sync.sh"
```

The [profiler builder](m7_profile_train.py) checks the source hash,
instruments a temporary copy and preserves the 200-step LR schedule.
The [capture launcher](m7_profile_warm.py) runs through step 100,
then records CPU and CUDA activities for steps 101–120 in a synchronized
window. It covers compiled BF16 GPT-125M Flash batches 16/32/64/128,
GPT-125M cuDNN batch 128, and GPT-1.3B Flash and cuDNN batch 16.
Each existing trace is checked for expected markers and GPU activity before
being reused. Choose a new directory for an independent replication.

## Two B200s

```bash
CUDA_VISIBLE_DEVICES=0,1 bash "$M7/runners/m7_ddp_profile.sh"
CUDA_VISIBLE_DEVICES=0,1 bash "$M7/runners/m7_ddp_sweep.sh"
CUDA_VISIBLE_DEVICES=0,1 bash "$M7/runners/m7_overlap.sh"
```

These reproduce the preliminary two-rank design only. Each launcher
records its own run directory and publishes an archive under the name
expected by the analysis. An existing archive blocks replacement. Profiles
capture steps 51–55. The 16 unprofiled runs measure 150 steps each after
50 warmup steps. Preserve the logs for replica and timing checks.

## Analyze new inputs without changing published results

```bash
bash "$M7/runners/analyze_new.sh" "$M7_ROOT"
```

This writes a separate analysis directory and records fresh checksums.
The original [reproduce.sh](../reproduce.sh) checks the historical hashes
and is intended only for the historical inputs. The analyzers enforce
observed kernel names, counts and layouts. Investigate changes in software
or dispatch if an assertion fails. Review logs and traces for local
metadata before sharing.

## Offline checks

Run `python -B experiments/check_runners.py` from the updated repository
root on Linux with NumPy and Bash. No GPU is required. Pass a directory
containing the seven warm traces as the optional first argument to verify
their CPU annotations and presence of GPU kernels. These checks also inspect
the M6 diagnostic records. They do not execute CUDA kernels.
