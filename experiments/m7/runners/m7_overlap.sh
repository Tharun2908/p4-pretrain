#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
[[ ! -e "$root/m7-overlap.tar.gz" ]] || { echo "Archive exists, choose another M7_ROOT" >&2; exit 1; }
export OMP_NUM_THREADS=1
d=$(mktemp -d "$root/m7-overlap-XXXXXXXX")
echo "Results $d"
git rev-parse HEAD > "$d/commit.txt"
git status -sb
nvidia-smi --query-gpu=index,name,memory.free,utilization.gpu --format=csv
python - "$d/profile_train.py" <<'PY'
from pathlib import Path
import sys
s=Path('train.py').read_text()
def patch(old,new):
    global s
    if s.count(old)!=1:
        raise RuntimeError('Unexpected train.py layout: '+old)
    s=s.replace(old,new)
patch('ddp_model = model = DDP(\n                model,','ddp_model = model = DDP(\n                model, bucket_cap_mb=int(os.environ["M7_CAP"]),')
patch('        loss = train_step(step)\n','        if step == 51:\n            import json\n            from torch.profiler import profile, ProfilerActivity, record_function\n            outdir = os.environ["M7_DIR"]\n            assert world == 2 and ddp_model is not None\n            stats = ddp_model._get_ddp_logging_data()\n            keys = ("bucket_cap_bytes", "bucket_sizes", "rebuilt_bucket_sizes",\n                    "has_rebuilt_buckets", "total_parameter_size_bytes", "iteration")\n            info = {k:stats.get(k) for k in keys}\n            print("M7 rank",rank,info,flush=True)\n            with open(f"{outdir}/rank{rank}-buckets.json","w") as stream:\n                json.dump(info,stream)\n            assert stats["bucket_cap_bytes"] == int(os.environ["M7_CAP"])*1024*1024\n            dist.barrier()\n            sync()\n            capture = profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA])\n            capture.start()\n        if 51 <= step <= 55:\n            with record_function(f"M7/step_{step}"):\n                loss = train_step(step)\n        else:\n            loss = train_step(step)\n')
patch('            dt = time.perf_counter() - t_last\n','            dt = time.perf_counter() - t_last\n'+'            if step == 55:\n                sync()\n                capture.stop()\n                capture.export_chrome_trace(f"{outdir}/rank{rank}.json")\n                dist.barrier()\n                sync()\n')
compile(s,'profile_train.py','exec')
Path(sys.argv[1]).write_text(s)
PY
for cap in 25 100 250 50; do
    export M7_CAP=$cap M7_DIR="$d/cap$cap"
    mkdir "$M7_DIR"
    echo "Profiling $cap MiB"
    torchrun --standalone --nproc_per_node=2 "$d/profile_train.py" \
      --model gpt-125m --device cuda --strategy ddp --precision bf16 --backend flash \
      --micro-bs 16 --grad-accum 1 --steps 70 --bench-warmup 60 --log-every 5 \
      --seed 1337 --dry-run --verify-ddp-replicas >"$M7_DIR/run.log" 2>&1 || { tail -40 "$M7_DIR/run.log"; exit 1; }
    grep 'DDP VERIFY] PASS' "$M7_DIR/run.log"
    python - <<'PY'
import os,json
from pathlib import Path
d=Path(os.environ['M7_DIR'])
for rank in (0,1):
    meta=json.loads((d/f'rank{rank}-buckets.json').read_text())
    sizes=list(map(int,meta['rebuilt_bucket_sizes'].split(',')))
    events=json.loads((d/f'rank{rank}.json').read_bytes())['traceEvents']
    nc=sorted([e for e in events if e.get('cat')=='kernel' and 'nccl' in e['name'].lower()],key=lambda e:e['ts'])
    print('rank',rank,'buckets',len(sizes),'NCCL kernels',len(nc),'last MiB',round(sizes[-1]/2**20,3))
    assert sum(sizes)==497903616
    assert len([e for e in events if e.get('cat')=='user_annotation' and e['name'].startswith('M7/step_')])==5
    assert [4*e['args']['In msg nelems'] for e in nc]==sizes*5
PY
done
tar -czf "$d.tar.gz" -C "$d" commit.txt cap25 cap50 cap100 cap250
ls -lh "$d.tar.gz"
publish_archive "$d.tar.gz" "m7-overlap.tar.gz"
