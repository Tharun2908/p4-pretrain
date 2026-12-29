# Reproducing the P4 experiments

[Project overview](../README.md) · [Benchmark report](training.md) · [Decision and issue history](p4_lab_log.md)

Use the repository root as the working directory. Commands below use Bash on Linux unless noted. The original measurements span multiple revisions. Each [run record](../runs/) contains its own provenance. The M6 convergence and M7 capture scripts use [759f9c0](https://github.com/Tharun2908/p4-pretrain/commit/759f9c05e6e10741ef3fb5fabd0653e333f91512) as the measured training revision.

## Choose a starting point

| Goal | Minimum inputs | What it checks |
|---|---|---|
| Inspect throughput and scaling | Checkout and Python 3.11 | JSON records and matched denominators |
| Audit reported convergence | NumPy, Matplotlib and the committed M6 records | Nine runs, paired seeds and evaluation schedules |
| Replay profiler analysis | The twelve external files listed in [SHA256SUMS](../experiments/m7/SHA256SUMS) | Trace intervals, measured backend gains and rank overlap |
| Train on FineWeb-Edu | Network access for preparation, verified tokens and a B200 for the reported runs | Fresh losses and training behavior |
| Validate distributed state and overlap | One node with two B200s for a pilot or four for the full comparison | Fresh distributed evidence |

## Continuous integration

The [CPU workflow](../.github/workflows/cpu.yml) runs two independent jobs on Ubuntu with Python 3.11. Both use the repository lock as a constraint for their selected PyPI packages.

- **Model, trainer and data pipeline** installs the PyTorch 2.8.0 CPU wheel, loads the GPT-2 tokenizer and runs `python -m pytest -q -rs`. The first tokenizer load downloads the encoding assets. The FineWeb exporter tests use fixtures. The [probe import tests](../tests/test_probe_imports.py) load the M0 and M4 scripts without starting distributed jobs. Three CUDA attention cases skip on CPU.
- **Benchmark and experiment checks** compiles tracked Python sources, checks Bash syntax, verifies the M1/M3 chart, tests the sampler and diagnostic records, and exercises synthetic distributed failure cases. The [evidence checker](../experiments/check_evidence.py) regenerates M6 tables in temporary storage and recomputes M7 paired gains, sweep summaries and rank overlap from committed CSVs.

A green run covers internal consistency of the saved evidence. The archive replay test skips without the external M7 inputs. GPU dispatch, live collectives, distributed checkpoint recovery and throughput still require separate runs.

## Check the saved evidence

Python 3.11 can run the following in Windows CMD or Bash without a GPU. The first command checks the README figure against M1-001 through M1-004 and M3-001 through M3-004 for weak scaling, plus M1-008 paired with M3-002 for exploratory strong scaling. The second runs offline tests of trainer generation, bucket validation and optimizer-state comparisons. One test skips without the archived sweep and overlap inputs. The third command audits the [December 29 results](../experiments/distributed/results/README.md) from committed tables.

```bash
python docs/scaling.py --check
python -B experiments/distributed/check.py
python -B experiments/distributed/verify_results.py
python bench.py --summarize runs/
```

For the analysis scripts, use a separate environment. The versions below match the [baseline lock](../requirements.lock). No PyTorch installation is needed for this group of commands.

```bash
python3.11 -m venv ../p4-analysis
source ../p4-analysis/bin/activate
python -m pip install numpy==2.4.6 matplotlib==3.11.2
python -B experiments/m6/run.py --test-data-only
python -B experiments/check_runners.py
python -B experiments/check_evidence.py
```

The sampler test generates a synthetic indexing plan. The runner check also uses Bash to check launcher syntax. Neither downloads data. To regenerate results, copy the analysis directories first. This keeps tracked tables and figures intact.

```bash
scratch=$(mktemp -d)
cp -R experiments "$scratch/"
python -B "$scratch/experiments/m6/analyze.py"
diff -ru experiments/m6/results "$scratch/experiments/m6/results"
```

Compare CSV values first if local plotting libraries or fonts change the PNG files. With access to the original M7 inputs, set D to their absolute directory and run the following in the same shell.

```bash
D=/absolute/path/to/archived-inputs
python -B experiments/check_runners.py "$D"
python -B experiments/distributed/check.py "$D"
bash "$scratch/experiments/m7/reproduce.sh" "$D"
```

The replay verifies the archived SHA256 values before analysis. New captures have different timestamps and hashes. Use the [new-capture instructions](../experiments/m7/runners/README.md) for fresh measurements. Without raw traces, inspect the committed [component fits](../experiments/m7/step107/results/fits.csv), [paired measurements](../experiments/m7/step109/pairs.csv), [sweep](../experiments/m7/step113/summary.csv) and [rank summaries](../experiments/m7/step114/ranks.csv).

## Training environment

For the CPU smoke test alone, use Python 3.11 in a virtual environment with PyTorch 2.8.0 and NumPy. For instance, run `python -m pip install torch==2.8.0 numpy==2.4.6` and use the [tiny training command](../README.md#run-locally). The full test suite also needs the data pipeline dependencies.

The [cluster setup](../setup_env.sh) assumes a Linux pod with persistent storage at `/workspace`, the checkout at `/workspace/p4/p4-pretrain` and an NVIDIA driver supplied by the host. Review the script before using it on a different machine. It provisions the Python environment and checks the native compiler for Triton.

```bash
cd /workspace/p4/p4-pretrain
bash setup_env.sh
source /workspace/p4/p4env.sh
python -m pytest -q -rs
python train.py --model gpt-tiny --device cpu --micro-bs 2 --steps 4 --bench-warmup 2 --log-every 1 --lr-warmup 2 --dry-run
```

The baseline uses PyTorch 2.8.0 with CUDA 12.8. On a B200 pod, this command exercises the M1 eager workload without writing an official result.

```bash
CUDA_VISIBLE_DEVICES=0 bash run_train.sh --model gpt-125m --device cuda --precision bf16 --backend flash \
  --micro-bs 16 --grad-accum 1 --steps 200 --bench-warmup 50 --log-every 10 --seed 1337 --dry-run
```

For the M3 eager DDP workload on four free GPUs, expose all four devices and add `--nproc-per-node 4 --strategy ddp` to the launcher. For compiled comparisons, add `--compile`. The launcher separates compiler caches by requested attention backend. Inspect the observed kernels in the log. To create a new official record, start from a clean checkout, remove `--dry-run` and supply a unique `--run-id`, a `--question` and a quantitative `--prediction` before launch.

### Distributed GPU probes

Run from the repository root in Bash on a four-GPU host. The scripts use the root modules via `PYTHONPATH`. The NCCL probe below writes to a fresh temporary directory so the historical benchmark records stay intact.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
torchrun --standalone --nproc_per_node=4 tests/distributed/ddp_smoke.py \
  --run-id M0-local --outdir "$(mktemp -d)" --prediction "Peak bus bandwidth above 600 GB/s on four B200s"
torchrun --standalone --nproc_per_node=4 tests/distributed/m4_zero1_smoke.py
torchrun --standalone --nproc_per_node=4 tests/distributed/m4_zero1_parity.py
for strategy in grad full; do
  torchrun --standalone --nproc_per_node=4 tests/distributed/m4_fsdp_smoke.py --strategy "$strategy"
  torchrun --standalone --nproc_per_node=4 tests/distributed/m4_parity_probe.py --strategy "$strategy"
done
```

The two FSDP settings exercise gradient sharding and full sharding. See [M5](m5_tensor_parallel.md) for tensor-parallel and checkpoint probes. These commands exercise live collectives and are separate from the CPU tests.

### Transformer Engine

The baseline lock omits Transformer Engine. The M6 runs used a separate Python 3.11 environment with PyTorch 2.8.0+cu128, cuDNN 9.10.2.21 and Transformer Engine 2.19.0 (core, CUDA 12 and PyTorch extension). The cluster's `m6env.sh` is site-local. For an existing installation with the same NVIDIA wheel layout, the following makes the shared libraries visible before importing Transformer Engine.

```bash
source /workspace/envs/p4-m6/bin/activate
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
for lib in "$site"/nvidia/*/lib "$site"/torch/lib "$site"/transformer_engine/wheel_lib; do
  if [ -d "$lib" ]; then export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
done
python -c 'import torch, transformer_engine as te, transformer_engine.pytorch; print(torch.__version__, torch.version.cuda, te.__version__, torch.cuda.get_device_name(0))'
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -B tests/precision/m6_te_gpt_smoke.py
python -B tests/precision/m6_te_gpt_fp8_smoke.py
python -B tests/precision/m6_te_gpt_nvfp4_smoke.py
```

These commands check an existing installation. They do not build the TE extension. A successful import alone does not verify gradient quality. See [numerical probes](../experiments/m6/README.md#replicate-first-step-diagnostics) and [precision scope](m6_precision_protocol.md).

For the separate [12-step precision comparison](../experiments/m6/m6_te_gpt_train_compare.py), run `python -B experiments/m6/m6_te_gpt_train_compare.py` from the same shell.

## Prepare FineWeb-Edu

The 500-document M2 pilot tested the pipeline. The convergence study used the first 65,000 nonempty documents from [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9) at the pinned revision in [fetch_fineweb.py](../data_pipeline/fetch_fineweb.py). The larger run went directly from ingestion to exact deduplication. No additional quality-filter pass was applied.

Use the baseline environment on CPU. Create a fresh external directory. The original near-deduplication process peaked at approximately 7,478 MiB RSS, and the complete working directory occupied about 2 GiB plus caches. The implementation retains shingle sets in memory. Allow headroom when scaling up.

```bash
set -euo pipefail
P4_M6_DATA=$(mktemp -d /workspace/p4/m6-fw65k-XXXXXXXX)
export P4_M6_DATA
d="$P4_M6_DATA"
echo "$d"
python -m data_pipeline.fetch_fineweb --limit 65000 --output-dir "$d/source"
python -m data_pipeline.ingest --input "$d/source/raw.jsonl" --output "$d/ingest.jsonl"
python -m data_pipeline.exact_dedup --input "$d/ingest.jsonl" --output "$d/exact_dedup.jsonl"
python -m data_pipeline.near_dedup --input "$d/exact_dedup.jsonl" --output "$d/near_dedup.jsonl" \
  --threshold 0.8 --shingle-size 3 --bands 14 --rows 8
python -m data_pipeline.split --input "$d/near_dedup.jsonl" --output-dir "$d/split" --seed 42 --val-fraction 0.02
python -m data_pipeline.tokenize --split-dir "$d/split" --output-dir "$d/tokens"
python -m data_pipeline.shard --token-dir "$d/tokens" --output-dir "$d/shards_1m" --max-tokens-per-shard 1000000
(
  cd "$d"
  sha256sum -c <<'HASHES'
a0f774085e6e5abb5a9cdcbd3a8be9f7b78c93cd11575733e655e647bb8760a5  source/raw.jsonl
e35b59eb2cb8fd76a69b558d18f66fb106e245e7ed24400da20428c14992f17a  source/provenance.jsonl
f167bdc2895573d4a8dd95c69b324978231742f5a520a3b1f56822a1c18c3799  tokens/train.bin
c1f5317b40a0d16f592872586dbab102fe00da9b6ea64973dfba58417cb68973  tokens/val.bin
HASHES
)
```

The run removed 5 exact duplicates and 10 near duplicates. The group-aware split produced the following GPT-2 streams with one end-of-text token per document, stored as little-endian uint16.

| Split | Documents | Tokens including boundaries | Shards |
|---|---:|---:|---:|
| Train | 63,685 | 66,880,752 | 67 |
| Validation | 1,300 | 1,403,262 | 2 |

The convergence runner consumes the flat files under `tokens/`. Sharding verifies the storage path independently. Evaluation uses 1,370 full blocks of 1,024 targets. Preserve the printed dataset path when switching pods or shells. Compare the token hashes with the [recorded protocol](../experiments/m6/records/full/protocol.json) before training.

## Launch a fresh study

- **One B200, real data.** Follow the [M6 launcher](../experiments/m6/README.md) from the TE environment. Set `P4_M6_DATA` to the directory above and `P4_M6_OUTPUT` to a separate writable path. The launcher checks the historical revision and reuses verified completed runs on resume.
- **One or two B200s, synthetic data.** The [M7 capture guide](../experiments/m7/runners/README.md) covers warm profiling, paired benchmarks and two-rank overlap.
- **Four B200s, distributed validation.** Use the [distributed launcher](../experiments/distributed/README.md) on the current checkout. It writes the prediction and configuration before starting a detached worker. Check its status file after reconnecting. A two-rank pilot cannot establish the four-rank result.
