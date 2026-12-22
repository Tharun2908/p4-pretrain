"""python analyze.py /directory/with/both/archives"""
import csv
import json
import sys
import tarfile
from pathlib import Path
from statistics import median, mean

root = Path(sys.argv[1])
out = Path(__file__).resolve().parent


def union(events):
    result = []
    for a,b in sorted((e['ts'], e['ts']+e['dur']) for e in events):
        if result and result[-1][1] >= a:
            result[-1][1] = max(result[-1][1],b)
        else:
            result.append([a,b])
    return result


def shared(e, spans):
    a,b = e['ts'], e['ts']+e['dur']
    return sum(max(0,min(b,y)-max(a,x)) for x,y in spans)


def save(name, rows):
    with (out/name).open('w',newline='') as f:
        csv.writer(f).writerows(rows)


detail = [['rank','step','bucket','bytes','nccl_us','kernel_overlap_us','copy_overlap_us','any_overlap_us']]
summary = [['rank','nccl_ms','kernel_overlap_ms','kernel_pct','outside_kernels_ms','any_pct','outside_any_ms','last_ms','last_copy_ms']]
with tarfile.open(root/'m7-ddp25.tar.gz') as t:
    for rank in (0,1):
        info = json.load(t.extractfile(f'rank{rank}-buckets.json'))
        sizes = list(map(int,info['rebuilt_bucket_sizes'].split(',')))
        assert sum(sizes)==info['total_parameter_size_bytes']==497903616
        events = json.load(t.extractfile(f'rank{rank}.json'))['traceEvents']
        kernels = [e for e in events if e.get('cat')=='kernel']
        nc = sorted([e for e in kernels if 'nccl' in e['name'].lower()],key=lambda e:e['ts'])
        other = [e for e in kernels if 'nccl' not in e['name'].lower()]
        copies = [e for e in events if e.get('cat')=='gpu_memcpy']
        memsets = [e for e in events if e.get('cat')=='gpu_memset']
        spans = [union(group) for group in (other,copies,other+copies+memsets)]
        assert len(union(nc))==len(nc)==5*len(sizes)
        assert [e['args']['In msg nelems']*4 for e in nc]==sizes*5
        assert all(e['args']['dtype']=='Float' and e['args']['Collective name']=='allreduce' for e in nc)
        rows = []
        for i,e in enumerate(nc):
            step,j = divmod(i,len(sizes))
            rows.append([rank,51+step,j+1,sizes[j],e['dur'],*[shared(e,s) for s in spans]])
        detail.extend(rows)
        last = rows[len(sizes)-1::len(sizes)]
        total,k,c,a = [sum(col)/5000 for col in list(zip(*rows))[4:]]
        summary.append([rank,total,k,100*k/total,total-k,100*a/total,total-a,
                        mean(r[4] for r in last)/1000,mean(r[6] for r in last)/1000])
        print('Last bucket kernel overlap us', [r[5] for r in last])
        print('Per-step overlap %', [round(100*sum(r[5] for r in rows if r[1]==s)/sum(r[4] for r in rows if r[1]==s),2) for s in range(51,56)])
save('buckets.csv',detail)
save('summary.csv',summary)
with tarfile.open(root/'m7-sync-results.tar.gz') as t:
    runs = {Path(m.name).stem:json.load(t.extractfile(m)) for m in t if m.name.endswith('.json')}
assert len(runs)==6
pairs = [['pair','tps_1','tps_10','gain_pct','saved_ms']]
for i in range(1,4):
    rates = []
    for n in (1,10):
        r = runs[f'M7-sync-{i}-{n}']
        assert r['config']['log_every']==n and r['metrics']['measured_steps']==150
        assert r['config']==dict(runs['M7-sync-1-1']['config'],log_every=n)
        rates.append(r['metrics']['tokens_per_sec'])
    x,y = rates
    pairs.append([i,x,y,100*(y/x-1),16384000*(1/x-1/y)])
save('sync.csv',pairs)
print('Median paired gain',median(r[3] for r in pairs[1:]))
with tarfile.open(root/'m7-ddp25.tar.gz') as t:
    def stamps(rank):
        obj = json.load(t.extractfile(f'rank{rank}.json'))
        return obj['baseTimeNanoseconds'],sorted((e['ts'], e['ts']+e['dur']) for e in obj['traceEvents']
                                                if e.get('cat')=='kernel' and 'nccl' in e['name'].lower())
    a,x = stamps(0)
    b,y = stamps(1)
    assert a==b
    print('Median start and end differences (rank 0 minus 1, us)',
          [median(p[j]-q[j] for p,q in zip(x,y)) for j in (0,1)])
