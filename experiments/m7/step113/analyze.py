"""python analyze.py m7-sweep.tar.gz. Standard library only, assertions enabled."""
import csv
import json
import math
import re
import sys
import tarfile
from pathlib import Path
from statistics import median

def save(name,rows):
    with Path(__file__).with_name(name).open('w',newline='') as f:
        csv.writer(f).writerows(rows)

with tarfile.open(sys.argv[1]) as archive:
    data={Path(m.name).name:archive.extractfile(m).read() for m in archive if m.isfile()}
assert sum(k.endswith('.json') for k in data)==16
runs=[['cap_MiB','round','tok_s','paired_pct','mfu_pct','peak_GB','loss','p50_ms','p95_ms','typical_window_gain_pct']]
summary=[['cap_MiB','count','median_tok_s','median_paired_pct','wins','median_mfu_pct','median_p50_ms','median_p95_ms','median_typical_gain_pct','slow_windows_gt40ms','last_MiB']]
windows=[['cap_MiB','round','end_step','approx_mean_ms']]
layouts=[['cap_MiB','index','bytes','MiB']]
config=json.loads(data['r1-25.json'])['config']
assert config['world_size']==2 and config['tokens_per_step']==32768 and config['log_every']==10
for cap in (25,50,100,250):
    slow=0
    for i in range(1,5):
        key=f'r{i}-{cap}'
        r=json.loads(data[key+'.json'])
        m=r['metrics']
        assert r['cap']==cap and r['config']==config and m['measured_steps']==150
        assert math.isfinite(m['final_loss']) and m['warmup_steps_discarded']==50
        assert all('aten::_scaled_dot_product_flash_attention'+s in m['attn_kernels_observed'] for s in ('','_backward'))
        if i==1:
            sizes=r['sizes']
            layouts.extend([cap,j+1,x,x/2**20] for j,x in enumerate(sizes))
        assert sizes==r['sizes'] and sum(sizes)==497903616
        log=data[key+'.log'].decode()
        assert '148 parameter tensors identical across 2 ranks; all parameters finite' in log
        readings=re.findall(r'^step\s+(\d+)\s+\|\s*([\d,]+) tok/s',log,re.M)
        assert [int(s) for s,v in readings]==list(range(60,201,10))
        prev=0
        for s,v in readings:
            elapsed=(int(s)-50)*32768*1000/int(v.replace(',',''))
            ms=(elapsed-prev)/10
            prev=elapsed
            windows.append([cap,i,s,ms])
            slow+=int(ms>40)
        assert abs(int(v.replace(',',''))-m['tokens_per_sec'])<=0.6
        base=json.loads(data[f'r{i}-25.json'])['metrics']
        gain=100*(m['tokens_per_sec']/base['tokens_per_sec']-1)
        typical=100*(base['step_time_p50_ms']/m['step_time_p50_ms']-1)
        runs.append([cap,i,m['tokens_per_sec'],gain,100*m['mfu'],m['peak_mem_gb'],m['final_loss'],m['step_time_p50_ms'],m['step_time_p95_ms'],typical])
    x=list(zip(*runs[-4:]))
    summary.append([cap,len(sizes),median(x[2]),median(x[3]),sum(v>0 for v in x[3]),median(x[4]),median(x[7]),median(x[8]),median(x[9]),slow,sizes[-1]/2**20])
save('runs.csv',runs)
save('summary.csv',summary)
save('windows.csv',windows)
save('layouts.csv',layouts)
