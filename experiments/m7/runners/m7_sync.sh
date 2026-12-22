#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
[[ ! -e "$root/m7-sync-results.tar.gz" ]] || { echo "Archive exists, choose another M7_ROOT" >&2; exit 1; }
export TORCHINDUCTOR_CACHE_DIR="$M7_CACHE/flash"
out=$(mktemp -d "$root/m7-sync-XXXXXXXX")
echo "Results $out"
prediction="GPT-125M B16 Flash: synchronizing every 10 steps improves median paired measured throughput by 2% versus every step. Reporting itself is excluded."
echo "$prediction" > "$out/prediction.txt"
git rev-parse HEAD >> "$out/prediction.txt"
nvidia-smi > "$out/gpu.txt"
for spec in 1-10 1-1 2-1 2-10 3-10 3-1; do
    id="M7-sync-$spec"
    python -u train.py --model gpt-125m --device cuda --precision bf16 --compile \
        --backend flash --micro-bs 16 --grad-accum 1 --steps 200 --bench-warmup 50 \
        --log-every "${spec#*-}" --seed 1337 --run-id "$id" --outdir "$out" \
        --question "How does the timing window affect single-GPU measured throughput?" \
        --prediction "$prediction" > "$out/$id.log" 2>&1 || { tail -35 "$out/$id.log"; exit 1; }
    test -s "$out/$id.json"
    grep 'ACTUAL' "$out/$id.log" || tail -4 "$out/$id.log"
done
python - "$out" <<'PY' | tee "$out/summary.txt"
import sys,json,statistics,math
from pathlib import Path
out=Path(sys.argv[1])
gains=[]
for i in range(1,4):
    rates=[]
    for n in (1,10):
        r=json.loads((out/f'M7-sync-{i}-{n}.json').read_text())
        m=r['metrics']
        assert r['config']['log_every']==n and m['measured_steps']==150
        assert math.isfinite(m['final_loss']) and m['tokens_per_sec']>0
        rates.append(m['tokens_per_sec'])
    a,b=rates
    gains.append(100*(b/a-1))
    print(i,'tok/s every step',a,'every ten',b,'gain %',round(gains[-1],3),
          'ms saved/step',round(16384000*(1/a-1/b),4))
print('Median paired gain %',round(statistics.median(gains),3))
PY
tar -czf "$out.tar.gz" -C "$root" "$(basename "$out")"
echo "Archive $out.tar.gz"
publish_archive "$out.tar.gz" "m7-sync-results.tar.gz"
