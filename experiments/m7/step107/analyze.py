"""Analyze the four M7 warm Kineto captures. Python 3.10+, matplotlib."""
import argparse
import csv
import hashlib
import json
import statistics as st
from collections import Counter
from pathlib import Path

BATCH = [16, 32, 64, 128]
TOK = [b * 1024 for b in BATCH]
M1 = [1000*t/r for t, r in zip(TOK, [686697, 723974, 757145, 774236])]


def fit(y, x=TOK):
    slope, offset = st.linear_regression(x, y)
    err = sum((yi - offset - slope*xi)**2 for xi, yi in zip(x, y))
    ss = sum((v-st.mean(y))**2 for v in y)
    return [slope*1e6, offset, 1-err/ss if ss else None]


def family(name):
    for key, label in [
        ('nvjet', 'GEMM'), ('cublasLt', 'GEMM'),
        ('pytorch_flash', 'Flash'), ('log_softmax', 'Loss'),
        ('nll_loss', 'Loss'), ('layer_norm', 'LayerNorm'),
        ('gelu', 'GELU'), ('FillFunctor', 'Fill'),
        ('fused_sum', 'Sum'), ('fused_cat', 'Concat'),
        ('to_copy', 'Copy/cast'), ('embedding', 'Embedding')]:
        if key in name:
            return label
    return 'Other'


def analyze(path):
    raw = path.read_bytes()
    trace = json.loads(raw)
    assert trace['deviceProperties'][0]['name'] == 'NVIDIA B200'
    events = trace['traceEvents']
    def select(cat, name=None):
        return sorted([i for i in events if i.get('cat') == cat and
                       (name is None or i['name'] == name)], key=lambda i:i['ts'])
    k = select('kernel')
    assert len({i['tid'] for i in k}) == 1
    assert not select('gpu_memcpy') and not select('gpu_memset')
    gaps = [b['ts']-a['ts']-a['dur'] for a,b in zip(k,k[1:])]
    assert min(gaps) >= -0.01
    w, = select('user_annotation','M7/window')
    edge = w['dur'] - (k[-1]['ts']+k[-1]['dur']-k[0]['ts'])
    assert edge >= 0 and w['ts'] <= k[0]['ts']
    n = 20
    def markers(name):
        m = select('gpu_user_annotation',name)
        assert len(m) == n
        return m
    fw, clip, opt = map(markers, ['M7/forward','M7/clip','Optimizer.step#AdamW.step'])
    phases, groups, names = Counter(), Counter(), Counter()
    def indices(m):
        return [j for j,v in enumerate(k) if m['ts']-.01 <= v['ts'] < m['ts']+m['dur']]
    last = -1
    for f,c,o in zip(fw,clip,opt):
        a,b,d = map(indices, (f,c,o))
        assert (len(a),len(b),len(d)) == (176,23,11)
        assert 'embedding_2' in k[a[2]]['name'] and 'arange' in k[a[-1]]['name']
        assert last < a[0] <= last+2 and a[-1] < b[0] and b[-1]+1 == d[0]
        assert any('Adam' in k[j]['name'] for j in d)
        for label, ix in [('Setup',range(last+1,a[0])),('Forward',a),
                          ('Backward region',range(a[-1]+1,b[0])),
                          ('Clip',b),('AdamW',d)]:
            for j in ix:
                v = k[j]
                g = family(v['name']) if label in ('Forward','Backward region') else label
                phases[label] += v['dur']
                groups[g] += v['dur']
                names[(label,g,v['name'])] += v['dur']
        last = d[-1]
    assert last == len(k)-1
    for table in phases, groups:
        table['Kernel gaps'] = sum(gaps)
        table['Window edges'] = edge
        assert abs(sum(table.values())-w['dur']) < .01
    sync = select('cuda_runtime','cudaDeviceSynchronize')
    info = dict(sha256=hashlib.sha256(raw).hexdigest(), kernels=len(k),
                sync_ms=[v['dur']/1000 for v in sync],
                sync_start_ms=[(v['ts']-w['ts'])/1000 for v in sync],
                window_ms=w['dur']/1000, max_gap_us=max(gaps),
                zero_grad_host_ms_per_step=sum(v['dur'] for v in
                    select('user_annotation','M7/zero_grad'))/(1000*n))
    return (w['dur']/(1000*n), *({l:v/(1000*n) for l,v in t.items()}
                                for t in (phases,groups,names)),info)


def write(path, rows):
    with path.open('w',newline='') as f:
        csv.writer(f).writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('traces',type=Path)
    parser.add_argument('--out',type=Path,default=Path('results'))
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True,parents=True)
    data = [analyze(args.traces/f'm7-125m-compiled-b{b}-warm.json') for b in BATCH]
    y = [r[0] for r in data]
    rows = [['view','component',*['ms_b'+str(b) for b in BATCH],
             'slope_ns_per_token','intercept_ms','r2']]
    rows += [['total',label,*vals,*fit(vals)] for label,vals in [('M1',M1),('M7',y)]]
    for j,key in [(1,'phase'),(2,'family')]:
        for label in sorted(set().union(*(r[j] for r in data))):
            vals = [r[j].get(label,0) for r in data]
            rows.append([key,label,*vals,*fit(vals)])
    write(out/'fits.csv',rows)
    write(out/'kernels.csv',[['batch','phase','family','kernel','ms_per_step','ns_per_token']]+
          [[b,*key,v,1e6*v/t] for b,t,r in zip(BATCH,TOK,data) for key,v in r[3].items()])
    (out/'checks.json').write_text(json.dumps(dict(zip(BATCH,[r[4] for r in data])),indent=2))
    write(out/'sensitivity.csv',[['excluded_batch','slope_ns_per_token','intercept_ms','r2']]+
          [[b,*fit(y[:i]+y[i+1:],TOK[:i]+TOK[i+1:])] for i,b in enumerate(BATCH)])
    plot(out,rows,y)


def plot(out,rows,y):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(2,2,figsize=(12,8),layout='constrained')
    navy,teal,orange = '#193752','#00877b','#cb5528'
    fig.suptitle('GPT-125M   /   B200   •   BF16   •   Compiled Flash   •   1,024 tokens per sequence',
                 fontsize=16,color=navy)
    for a in ax.flat:
        a.spines[['right','top']].set_visible(False)
        a.set_axisbelow(True)
        a.grid(axis='y',alpha=.2)
    a = ax[0,0]
    for v,l,c,m in [(M1,'M1 benchmark',navy,'o'),(y,'M7 profile',orange,'x')]:
        s,i,_ = fit(v)
        a.plot(BATCH,[i+s*t/1e6 for t in TOK],color=c,alpha=.7)
        a.scatter(BATCH,v,marker=m,color=c,label=l)
    a.set(title='Mean step time (ms) vs micro-batch',xticks=BATCH)
    a.legend(frameon=False)
    a = ax[0,1]
    delta = [100*(v/m-1) for v,m in zip(y,M1)]
    a.bar(list(map(str,BATCH)),delta,color=teal)
    a.axhline(0,color=navy,lw=1)
    a.set_title('M7 elapsed time relative to M1 (%)')
    for a,view,idx,title in [(ax[1,0],'phase',7,'M7 intercept contributions (ms)'),
                             (ax[1,1],'family',6,'Largest fitted slopes (ns/token)')]:
        entries = sorted([(r[idx],r[1]) for r in rows if r[0]==view],reverse=True)[:8]
        for j,(v,l) in enumerate(entries):
            a.barh(l,v,color=teal if v>=0 else orange)
            a.text(max(v,0)+entries[0][0]*.02,j,f'{v:.3f}' if idx==7 else f'{v:.1f}',va='center')
        a.invert_yaxis()
        a.set_xlim(right=entries[0][0]*1.3)
        a.set_title(title)
    fig.savefig(out/'overview.png',dpi=155)


if __name__ == '__main__':
    main()
