#!/usr/bin/env bash
# Run from the repository root in an activated P4 environment.
set -eo pipefail
test -f train.py
test -f bench.py
if [[ -n "$(git status --porcelain)" ]]; then
    echo "Measured runs require a clean checkout. See git status below."
    git status -sb
    exit 1
fi
root=${M7_ROOT:-/workspace/p4/diagnostics}
mkdir -p "$root"
out=$(mktemp -d "$root/m7-pairs-XXXXXXXX")
echo "Results directory $out"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ "$CUDA_VISIBLE_DEVICES" != *,* ]]
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
prediction="At B128, cuDNN improves median paired throughput by 5% over Flash. A 15% reduction in Flash-equivalent time predicts 4.2% higher throughput. No assumed convergence benefit."
printf '%s\n' "$prediction" > "$out/prediction.txt"
git rev-parse HEAD >> "$out/prediction.txt"
nvidia-smi > "$out/gpu.txt"
for spec in 1-flash 1-cudnn 2-cudnn 2-flash 3-flash 3-cudnn; do
    backend=${spec#*-}
    export TORCHINDUCTOR_CACHE_DIR="/workspace/.cache/p4-inductor/$backend"
    id="M7-125M-B128-$spec"
    python -u train.py --model gpt-125m --device cuda --precision bf16 --compile \
        --backend "$backend" --micro-bs 128 --grad-accum 1 --steps 200 \
        --bench-warmup 50 --log-every 10 --seed 1337 --run-id "$id" \
        --question "Does cuDNN improve GPT-125M B128 throughput over Flash on one B200?" \
        --prediction "$prediction" --outdir "$out" 2>&1 | tee "$out/$id.log"
    test -s "$out/$id.json"
done
python - "$out" <<'PY' | tee "$out/summary.txt"
import json, math, sys
from pathlib import Path
from statistics import median
root = Path(sys.argv[1])
gains, points = [], []
for pair in range(1,4):
    a,b = [json.loads((root/f'M7-125M-B128-{pair}-{name}.json').read_text())['metrics']
           for name in ('flash','cudnn')]
    for name,m in zip(('flash','cudnn'),(a,b)):
        assert math.isfinite(m['first_loss']) and m['mfu'] and m['tokens_per_sec']>0
        print(pair,name,m['tokens_per_sec'],'tok/s',round(100*m['mfu'],3),'% MFU',
              'initial loss',m['first_loss'])
    gains.append(100*(b['tokens_per_sec']/a['tokens_per_sec']-1))
    points.append(100*(b['mfu']-a['mfu']))
print('Paired throughput %',gains,'median',median(gains))
print('Paired MFU points',points,'median',median(points))
PY
echo "Results directory $out"
