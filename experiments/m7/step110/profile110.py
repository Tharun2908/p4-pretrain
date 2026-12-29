"""Run with Python 3.10+ and the directory containing the M7 traces."""
import csv
import json
import sys
from bisect import bisect_left
from collections import Counter
from pathlib import Path


root = Path(sys.argv[1])
out = Path(__file__).resolve().parent
backends = ('flash', 'cudnn')


def save(name, rows):
    with (out / name).open('w', newline='') as f:
        csv.writer(f).writerows(rows)


def profile(filename, backend):
    trace = json.loads((root / filename).read_bytes())
    events = trace['traceEvents']
    w, = [e for e in events if e.get('name') == 'M7/window']
    steps = [e for e in events if e.get('cat') == 'user_annotation'
             and e['name'].startswith('M7/step_')]
    n = len(steps)
    assert n == 20 and trace['deviceProperties'][0]['name'] == 'NVIDIA B200'
    k = sorted([e for e in events if e.get('cat') == 'kernel'], key=lambda e:e['ts'])
    assert len({e['tid'] for e in k}) == 1
    assert w['ts'] <= k[0]['ts'] and k[-1]['ts']+k[-1]['dur'] <= w['ts']+w['dur']
    assert all(a['ts']+a['dur'] <= b['ts']+.01 for a,b in zip(k,k[1:]))
    assert not any(e.get('cat') in ('gpu_memcpy','gpu_memset') for e in events)
    layers = 24 if '1.3b' in filename else 12
    starts = [i['ts'] for i in k]
    tags = {}
    for marker, group in [('M7/clip','Clip'), ('Optimizer.step#AdamW.step','AdamW')]:
        spans = [i for i in events if i.get('cat') == 'gpu_user_annotation' and i['name'] == marker]
        assert len(spans) == n
        sizes = set()
        for span in spans:
            left = bisect_left(starts,span['ts']-.01)
            right = bisect_left(starts,span['ts']+span['dur'])
            sizes.add(right-left)
            assert right > left
            if group=='AdamW':
                assert any('Adam' in i['name'] for i in k[left:right])
            for j in range(left,right):
                assert j not in tags
                tags[j] = group
        assert len(sizes) == 1
    rules = [('Forward','flash_fwd_kernel','flash_fprop'),
             ('Main backward','flash_bwd_dq_dk_dv','flash_bprop'),
             ('Dot product','flash_bwd_dot','compute_dot_do_o'),
             ('dQ conversion','flash_bwd_convert','convert_dq_to_16bits')]
    times, counts = Counter(), Counter()
    for j,e in enumerate(k):
        name = e['name']
        if 'pytorch_flash::' in name or 'cudnn' in name:
            assert ('cudnn' in name) == (backend == 'cudnn')
            label, = [r[0] for r in rules if r[1+backends.index(backend)] in name]
            counts[label] += 1
        elif j in tags:
            label = tags[j]
        elif 'nvjet' in name or 'cublasLt' in name:
            label = 'GEMM'
        elif 'log_softmax' in name or 'nll_loss' in name:
            label = 'Loss'
        elif 'layer_norm' in name:
            label = 'LayerNorm fused'
        elif 'gelu' in name:
            label = 'GELU'
        else:
            label = 'Remaining kernels'
        times[label] += e['dur']/(1000*n)
    assert all(counts[r[0]] == layers*n for r in rules)
    wall = w['dur']/(1000*n)
    times['Gaps and window edges'] = wall - sum(times.values())
    attn = sum(times[r[0]] for r in rules)
    times['Backward subtotal'] = attn-times['Forward']
    times['Attention subtotal'] = attn
    times['Outside attention'] = wall-attn
    times['Window total'] = wall
    return times

f = profile('m7-1.3b-flash-b16-warm.json','flash')
c = profile('m7-1.3b-cudnn-b16-warm.json','cudnn')
save('profile.csv',[['component','flash_ms','cudnn_ms','saved_ms','reduction_pct']]+
     [[k,f[k],c[k],f[k]-c[k],100*(1-c[k]/f[k])] for k in f])
print('Profile throughput change %',100*(f['Window total']/c['Window total']-1))
rows = [['trace','component','ms','step_pct']]
for p,b in [('m7-125m-compiled-b16-warm.json','flash'), ('m7-125m-compiled-b128-warm.json','flash'),
            ('m7-125m-cudnn-b128-warm.json','cudnn'),('m7-1.3b-flash-b16-warm.json','flash'),
            ('m7-1.3b-cudnn-b16-warm.json','cudnn')]:
    if not (root/p).exists():
        continue
    t = f if '1.3b-flash' in p else c if '1.3b-cudnn' in p else profile(p,b)
    for k,v in t.items():
        rows.append([p,k,v,100*v/t['Window total']])
save('shares.csv',rows)
