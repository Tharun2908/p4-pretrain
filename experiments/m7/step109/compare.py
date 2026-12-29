"""Run with Python 3.10+ and the directory containing the two traces and paired archive."""
import csv
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path
from statistics import median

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
    rules = [('Forward','flash_fwd_kernel','flash_fprop'),
             ('Main backward','flash_bwd_dq_dk_dv','flash_bprop'),
             ('Dot product','flash_bwd_dot','compute_dot_do_o'),
             ('dQ conversion','flash_bwd_convert','convert_dq_to_16bits')]
    times, counts = Counter(), Counter()
    for e in k:
        name = e['name']
        if 'pytorch_flash::' in name or 'cudnn' in name:
            assert ('cudnn' in name) == (backend == 'cudnn')
            label, = [r[0] for r in rules if r[1+backends.index(backend)] in name]
            counts[label] += 1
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
    assert all(counts[r[0]] == 12*n for r in rules)
    wall = w['dur']/(1000*n)
    times['Gaps and window edges'] = wall - sum(times.values())
    attn = sum(times[r[0]] for r in rules)
    times['Backward subtotal'] = attn-times['Forward']
    times['Attention subtotal'] = attn
    times['Outside attention'] = wall-attn
    times['Window total'] = wall
    return times


f = profile('m7-125m-compiled-b128-warm.json','flash')
c = profile('m7-125m-cudnn-b128-warm.json','cudnn')
save('profile.csv',[['component','flash_ms','cudnn_ms','saved_ms','reduction_pct']]+
     [[k,f[k],c[k],f[k]-c[k],100*(1-c[k]/f[k])] for k in f])
with tarfile.open(root/'m7-125m-paired-results.tar.gz','r:gz') as archive:
    records = [json.load(archive.extractfile(m)) for m in archive
               if m.isfile() and m.name.endswith('.json')]
assert len(records) == 6
runs = {}
for rec in records:
    cfg, env, m = rec['config'], rec['env'], rec['metrics']
    b = cfg['backend']
    assert cfg == dict(records[0]['config'],backend=b)
    assert env == records[0]['env'] and not env['git_dirty']
    assert rec['prediction'] == records[0]['prediction']
    assert cfg['tokens_per_step'] == 131072 and m['measured_steps'] == 150
    for suffix in ('','_backward'):
        assert f'aten::_scaled_dot_product_{b}_attention{suffix}' in m['attn_kernels_observed']
    runs[rec['run_id']] = m
rows = []
for i in range(1,4):
    a,b = [runs[f'M7-125M-B128-{i}-{backend}'] for backend in backends]
    x,y = a['tokens_per_sec'],b['tokens_per_sec']
    rows.append([i,x,y,a['peak_mem_gb'],b['peak_mem_gb'],100*a['mfu'],100*b['mfu'],
                 100*(y/x-1),100*(b['mfu']-a['mfu']),131072000*(1/x-1/y)])
save('pairs.csv',[['pair','flash_tps','cudnn_tps','flash_peak_gb','cudnn_peak_gb',
                   'flash_mfu_pct','cudnn_mfu_pct','gain_pct','mfu_pp','saved_ms']]+rows)
print('Median paired gain (%), MFU points, ms saved:',[median(v) for v in list(zip(*rows))[-3:]])
