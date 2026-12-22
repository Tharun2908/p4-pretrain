#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
[[ ! -e "$root/m7-sweep.tar.gz" ]] || { echo "Archive exists, choose another M7_ROOT" >&2; exit 1; }
export OMP_NUM_THREADS=1
d=$(mktemp -d "$root/m7-sweep-XXXXXXXX")
echo "Results $d"
git rev-parse HEAD > "$d/commit.txt"
nvidia-smi > "$d/gpu.txt"
echo "Prediction: median paired throughput gains versus 25 MiB within +/-3% for each cap. Four balanced rounds. One fresh process group per run." > "$d/prediction.txt"
python - "$d" <<'PY'
from pathlib import Path
import sys
s=Path('train.py').read_text()
def replace(a,b):
    global s
    if s.count(a)!=1:
        raise RuntimeError('Unexpected train.py layout: '+a)
    s=s.replace(a,b)
replace('ddp_model = model = DDP(\n                model,','ddp_model = model = DDP(\n                model, bucket_cap_mb=int(os.environ["M7_CAP"]),')
replace('    if rec is not None:\n        rec.finish', '''    import json
    cap = int(os.environ["M7_CAP"])
    info = ddp_model._get_ddp_logging_data()
    sizes = [int(x) for x in info["rebuilt_bucket_sizes"].split(",")]
    assert world == 2 and info["bucket_cap_bytes"] == cap*1048576
    assert sum(sizes)==info["total_parameter_size_bytes"]==497903616
    layouts = [None]*world
    dist.all_gather_object(layouts,sizes)
    assert layouts[0]==layouts[1]
    if master:
        with open(os.environ["M7_RESULT"],"w") as stream:
            json.dump(dict(cap=cap,sizes=sizes,config=config,metrics=out),stream)
    if rec is not None:
        rec.finish''')
compile(s,'sweep_train.py','exec')
(Path(sys.argv[1])/'sweep_train.py').write_text(s)
PY
round=0
for order in "25 50 250 100" "50 100 25 250" "100 250 50 25" "250 25 100 50"; do
    round=$((round+1))
    for cap in $order; do
        echo "Round $round cap $cap MiB"
        base="$d/r$round-$cap"
        export M7_CAP=$cap M7_RESULT="$base.json"
        torchrun --standalone --nproc_per_node=2 "$d/sweep_train.py" \
          --strategy ddp --model gpt-125m --device cuda --precision bf16 --backend flash \
          --micro-bs 16 --grad-accum 1 --steps 200 --bench-warmup 50 --log-every 10 \
          --seed 1337 --dry-run --verify-ddp-replicas >"$base.log" 2>&1 || { tail -45 "$base.log"; exit 1; }
        grep -F 'DDP VERIFY] PASS' "$base.log"
        grep -E '^step +200 ' "$base.log" || tail -4 "$base.log"
        test -s "$base.json"
    done
done
python - "$d" <<'PY' | tee "$d/summary.txt"
import json,sys,math
from pathlib import Path
from statistics import median
d=Path(sys.argv[1])
for cap in (25,50,100,250):
    runs=[json.loads((d/f'r{i}-{cap}.json').read_text()) for i in range(1,5)]
    assert all(r['cap']==cap and r['metrics']['measured_steps']==150 and math.isfinite(r['metrics']['final_loss']) for r in runs)
    rates=[r['metrics']['tokens_per_sec'] for r in runs]
    if cap==25:
        baseline=rates
    gains=[100*(x/y-1) for x,y in zip(rates,baseline)]
    print(cap,'MiB, buckets',[len(r['sizes']) for r in runs],'median tok/s',round(median(rates)),
          'paired %',[round(v,3) for v in gains],'median %',round(median(gains),3))
PY
tar -czf "$d.tar.gz" -C "$d" .
publish_archive "$d.tar.gz" "m7-sweep.tar.gz"
