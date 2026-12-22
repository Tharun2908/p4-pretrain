#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
[[ ! -e "$root/m7-ddp25.tar.gz" ]] || { echo "Archive exists, choose another M7_ROOT" >&2; exit 1; }
export OMP_NUM_THREADS=1
M7_DIR=$(mktemp -d "$root/m7-ddp25-XXXXXXXX")
export M7_DIR
echo "Output $M7_DIR"
git rev-parse HEAD > "$M7_DIR/commit.txt"
git status -sb
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
python - <<'PY'
from pathlib import Path
import os
source = Path('train.py').read_text()
def patch(old,new):
    global source
    if source.count(old)!=1:
        raise RuntimeError('Unexpected train.py layout: '+old)
    source=source.replace(old,new)
patch('ddp_model = model = DDP(\n                model,',
      'ddp_model = model = DDP(\n                model, bucket_cap_mb=25,')
patch('        loss = train_step(step)\n', '''        if step == 51:
            import json
            from torch.profiler import profile, ProfilerActivity, record_function
            outdir = os.environ["M7_DIR"]
            assert world == 2 and ddp_model is not None
            stats = ddp_model._get_ddp_logging_data()
            keys = ("bucket_cap_bytes", "bucket_sizes", "rebuilt_bucket_sizes",
                    "has_rebuilt_buckets", "total_parameter_size_bytes", "iteration")
            info = {k:stats.get(k) for k in keys}
            print("M7 rank",rank,info,flush=True)
            with open(f"{outdir}/rank{rank}-buckets.json","w") as stream:
                json.dump(info,stream)
            assert stats["bucket_cap_bytes"] == 25*1024*1024
            dist.barrier()
            sync()
            capture = profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA])
            capture.start()
        if 51 <= step <= 55:
            with record_function(f"M7/step_{step}"):
                loss = train_step(step)
        else:
            loss = train_step(step)
        if step == 55:
            sync()
            capture.stop()
            capture.export_chrome_trace(f"{outdir}/rank{rank}.json")
            dist.barrier()
            sync()
''')
# Exclude the whole diagnostic window from the throughput meter via 60 warmup steps.
compile(source,'profile_train.py','exec')
(Path(os.environ['M7_DIR'])/'profile_train.py').write_text(source)
PY
torchrun --standalone --nproc_per_node=2 "$M7_DIR/profile_train.py" \
    --model gpt-125m --device cuda --strategy ddp --precision bf16 --backend flash \
    --micro-bs 16 --grad-accum 1 --steps 70 --bench-warmup 60 --log-every 10 \
    --seed 1337 --dry-run --verify-ddp-replicas 2>&1 | tee "$M7_DIR/run.log"
python - <<'PY'
import os,json
from pathlib import Path
for rank in range(2):
    events=json.loads((Path(os.environ['M7_DIR'])/f'rank{rank}.json').read_bytes())['traceEvents']
    ks=[e for e in events if e.get('cat')=='kernel']
    nc=[e for e in ks if 'nccl' in e['name'].lower()]
    print('rank',rank,'kernels',len(ks),'NCCL kernels',len(nc),'streams',sorted(set(e['tid'] for e in ks)))
    assert nc and len([e for e in events if e.get('cat')=='user_annotation' and e['name'].startswith('M7/step_')])==5
PY
tar -czf "$M7_DIR.tar.gz" -C "$M7_DIR" rank{0,1}.json rank{0,1}-buckets.json run.log commit.txt
ls -lh "$M7_DIR.tar.gz"
publish_archive "$M7_DIR.tar.gz" "m7-ddp25.tar.gz"
