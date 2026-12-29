"""python overlap.py m7-overlap.tar.gz [m7-sweep.tar.gz]"""
import csv
import json
import sys
import tarfile
from pathlib import Path
from statistics import median, mean

def union(events):
    result=[]
    for a,b in sorted((e['ts'],e['ts']+e['dur']) for e in events):
        if result and result[-1][1]>=a:
            result[-1][1]=max(result[-1][1],b)
        else:
            result.append([a,b])
    return result

def shared(e,spans):
    start=e['ts']
    stop=start+e['dur']
    return sum(min(stop,b)-max(start,a) for a,b in spans if start<b and stop>a)

def save(name,rows):
    with Path(__file__).with_name(name).open('w',newline='') as f:
        csv.writer(f).writerows(rows)

def read(t,name):
    return json.load(t.extractfile(name))

sweep={}
if len(sys.argv)>2:
    with tarfile.open(sys.argv[2]) as t:
        sweep={Path(m.name).stem:read(t,m) for m in t if m.name.endswith('.json')}

detail=[['cap','rank','step','bucket','MiB','nccl_us','kernel_us','copy_us','any_us','name']]
stats=[['cap','rank','nccl_ms','kernel_ms','kernel_pct','outside_kernel_ms','any_pct','outside_any_ms','last_ms','last_kernel_ms','last_copy_ms','last_outside_any_ms','first_to_last_start_ms']]
lags=[['cap','median_start_us_r0_minus_r1','median_end_us_r0_minus_r1','median_abs_start_us','median_abs_end_us']]
with tarfile.open(sys.argv[1]) as t:
    for cap in (25,50,100,250):
        base=f'cap{cap}/'
        assert b'148 parameter tensors identical across 2 ranks; all parameters finite' in t.extractfile(base+'run.log').read()
        stamps=[]
        for rank in (0,1):
            tag=base+f'rank{rank}'
            info=read(t,tag+'-buckets.json')
            sizes=list(map(int,info['rebuilt_bucket_sizes'].split(',')))
            assert info['bucket_cap_bytes']==cap*2**20 and sum(sizes)==497903616
            if sweep:
                assert all(sweep[f'r{i}-{cap}']['sizes']==sizes for i in range(1,5))
            trace=read(t,tag+'.json')
            if rank==0:
                reference=sizes
                epoch=trace['baseTimeNanoseconds']
            assert sizes==reference and trace['baseTimeNanoseconds']==epoch
            events=trace['traceEvents']
            assert len([e for e in events if e.get('cat')=='user_annotation' and e['name'].startswith('M7/step_')])==5
            k=[e for e in events if e.get('cat')=='kernel']
            nc=sorted([e for e in k if 'nccl' in e['name'].lower()],key=lambda e:e['ts'])
            stamps.append([(e['ts'],e['ts']+e['dur']) for e in nc])
            assert len(union(nc))==len(nc)==5*len(sizes)
            assert [e['args']['In msg nelems']*4 for e in nc]==sizes*5
            assert all(e['args']['dtype']=='Float' and e['args']['Collective name']=='allreduce' for e in nc)
            other=[e for e in k if 'nccl' not in e['name'].lower()]
            copy=[e for e in events if e.get('cat')=='gpu_memcpy']
            mem=[e for e in events if e.get('cat')=='gpu_memset']
            spans=[union(g) for g in (other,copy,other+copy+mem)]
            rows=[]
            n=len(sizes)
            for i,e in enumerate(nc):
                step,j=divmod(i,n)
                rows.append([cap,rank,51+step,j+1,sizes[j]/2**20,e['dur'],*[shared(e,g) for g in spans],e['name']])
            detail.extend(rows)
            total,comp,cp,anytime=[sum(col)/5000 for col in list(zip(*rows))[5:9]]
            tail,tc,tp,ta=[sum(col)/5000 for col in list(zip(*rows[n-1::n]))[5:9]]
            span=mean(nc[i+n-1]['ts']-nc[i]['ts'] for i in range(0,len(nc),n))/1000
            stats.append([cap,rank,total,comp,100*comp/total,total-comp,100*anytime/total,total-anytime,tail,tc,tp,tail-ta,span])
        diffs=[[a[j]-b[j] for a,b in zip(*stamps)] for j in (0,1)]
        lags.append([cap,*map(median,diffs),*[median(map(abs,v)) for v in diffs]])
save('buckets.csv',detail)
save('ranks.csv',stats)
save('timing.csv',lags)
