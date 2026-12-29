"""Run with Python 3.11+, numpy and matplotlib. No GPU or network required."""
from pathlib import Path
import csv,json,math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
home=Path(__file__).resolve().parent
data=home/'records'
out=home/'results'
out.mkdir(exist_ok=True)
def read(p): return json.loads(p.read_text())
def check(test,msg):
 if not test: raise ValueError(msg)
def table(name,rows):
 with (out/(name+'.csv')).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
  w.writeheader()
  w.writerows(rows)
full=data/'full'
protocol=read(full/'protocol.json')
check('eb6bc36d752428c6124e998cb92723e7c3666b7be0106436f6e62523f95d8e1e'==protocol['runner'],'runner')
arms=protocol['arms']
names=['TE-BF16','FP8','FP8 calibrated','BF16','NVFP4']
colors=['#354567','#cf6115','#008479','#8060b0','#b42e5c']
summary=[]; vals=[]; training=[]; targets=[]; losses=[]; ref=None
for a in arms:
 p=full/a
 c=read(p/'config.json')
 common={k:v for k,v in c.items() if k not in ('arm','mode','recipe')}
 if ref is None: ref=common
 check(common==ref and c['arm']==a and c['runner_sha256']==protocol['runner'] and c['seed']==1337,a)
 s=read(p/'summary.json')
 rows=list(map(json.loads,(p/'metrics.jsonl').read_text().splitlines()))
 v=[r for r in rows if r['event']=='val']
 tr=[r for r in rows if r['event']=='train']
 cal=[r for r in rows if r['event']=='calibration']
 check(len(cal)==int(a=='fp8-calibrated') and all(r['extra_tokens']==16384 and r['optimizer_steps']==0 for r in cal),a)
 check([r['step'] for r in v]==list(range(0,4001,250)) and all(r['val_tokens']==1402880 and math.isclose(r['ppl'],math.exp(r['val_loss'])) for r in v),a)
 check([r['step'] for r in tr]==list(range(10,4001,10)) and all(0<=r['norms_above_clip']<=10 for r in tr),a)
 check(all(math.isfinite(x) for r in rows for x in r.values() if isinstance(x,float)),a)
 check(all(r['tokens']==r['step']*16384 for r in tr+v) and s['tokens']==65536000 and s['final_val_loss']==v[-1]['val_loss'],a)
 vals.extend(dict(arm=a,**r) for r in v)
 training.extend(dict(arm=a,**r) for r in tr)
 losses.append([r['val_loss'] for r in v])
 for cutoff in [6,5,4.75,4.5,4.45,4.42]:
  hit=next((r for r in v if r['val_loss']<=cutoff),{})
  targets.append(dict(arm=a,cutoff=cutoff,**{k:hit.get(k) for k in ('step','tokens','train_s','wall_s','val_loss')}))
 count=sum(r['norms_above_clip'] for r in tr)
 warm=sum(r['norms_above_clip'] for r in tr[:20])
 summary.append(dict(**s,ppl=v[-1]['ppl'],above_clip=count,above_clip_pct=count/40,warmup_count=warm,post_count=count-warm,peak_raw=max(r['max_raw_grad_norm'] for r in tr),post_peak=max(r['max_raw_grad_norm'] for r in tr[20:])))
table('summary',summary);table('validation',vals);table('targets',targets)
L=np.array(losses); x=np.arange(0,4001,250); delta=L[2]-L[1]
check(np.ptp(L[:,0])==0 and np.all(np.diff(L,axis=1)<0),'initial or monotonicity')
table('paired',[dict(step=int(t),default_fp8=f,calibrated_fp8=g,delta=g-f,default_abs_gap=abs(f-b),calibrated_abs_gap=abs(g-b)) for t,b,f,g in zip(x,*L[:3])])
print('Primary',delta[-1],abs(delta[-1])<.02,'Secondary',abs(L[2,1]-L[0,1])<abs(L[1,1]-L[0,1]),'lower',sum(delta<0))
print('Mean difference over post-start checks',delta[1:].mean())
aggregate=[];layers=[];grid=[]
for study in ['smoke','cal']:
 baseline=read(data/study/'te-bf16/config.json')
 for file in sorted((data/study).glob('*/*.json')):
  if file.stem not in ['gradient','update','repeat','discarded']:continue
  cfg=read(file.parent/'config.json')
  check(all(cfg[k]==baseline[k] for k in ('initial_sha256','order_sha256','data','warmup','seed')),file)
  r=read(file); by=r['by_layer']; check(len(by)==48,file)
  prefix=dict(study=study,arm=file.parent.name,probe=file.stem)
  aggregate.append(dict(**prefix,**r['aggregate'],fully_zero=sum(i['zeros_pct']==100 for i in by.values())))
  for k,m in by.items():layers.append(dict(**prefix,matrix=k,**m))
table('probes',aggregate);table('matrices',layers)
for a in ['fp8','fp8-calibrated']:
 for probe in ['gradient','update']:
  by=read(data/'cal'/a/(probe+'.json'))['by_layer']
  grid.append([[by[f'transformer.h.{i}.{k}.weight']['cosine'] for i in range(12)] for k in ['attn.c_attn','attn.c_proj','mlp.c_fc','mlp.c_proj']])
check(read(data/'cal/fp8/gradient.json')['by_layer']==read(data/'cal/fp8-calibrated/discarded.json')['by_layer'],'discarded gradient')
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#172942','axes.labelcolor':'#172942','axes.titleweight':'bold','axes.titlelocation':'left'})
fig,axs=plt.subplots(2,2,figsize=(12,7.8))
fig.subplots_adjust(top=.81,hspace=.47,wspace=.25,bottom=.11)
fig.text(.08,.935,'GPT-125M  /  FineWeb-Edu convergence',fontsize=20,weight='bold')
for j,(a,name,col) in enumerate(zip(arms,names,colors)):
 axs[0,0].plot(x,L[j],color=col,label=name,lw=2)
 axs[0,1].plot(x[1:],(L[j]-L[0])[1:],color=col,marker='.',lw=1.6)
 z=[r for r in training if r['arm']==a]
 axs[1,1].plot(np.arange(10,4001,10),np.cumsum([r['norms_above_clip'] for r in z]),color=col)
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.07,.91),ncol=5,frameon=False)
ax=axs[1,0];ax.fill_between(x,delta,0,color='#d1ece6');ax.plot(x,delta,'o-',ms=4,color=colors[2])
for ax,title in zip(axs.flat,['Validation loss  ·  nats/token','Loss relative to TE-BF16  ·  after step 0','Calibrated FP8 minus default FP8','Cumulative updates with raw norm > 1']):
 ax.set_title(title,pad=10);ax.grid(axis='y',alpha=.2);ax.set_xlabel('Optimizer step');ax.set_xlim(0,4000)
fig.text(.08,.019,'Seed 1337   /   1 × B200   /   Native BF16 evaluation every 250 steps   /   Negative differences indicate lower loss.',fontsize=10)
fig.savefig(out/'convergence.png',dpi=165)
fig,axes=plt.subplots(2,2,figsize=(12,5.9))
fig.subplots_adjust(left=.11,right=.91,top=.79,bottom=.13,wspace=.32,hspace=.58)
fig.text(.04,.925,'First-step cosine similarity to TE-BF16',fontsize=19,weight='bold')
fig.text(.04,.855,'Production warmup schedule   /   Gray cells have an all-zero gradient and undefined cosine.')
cmap=plt.cm.viridis.copy();cmap.set_bad('#dbdfe6')
for ax,arr,title in zip(axes.flat,grid,['Default FP8  /  gradient','Default FP8  /  AdamW update','Calibrated FP8  /  gradient','Calibrated FP8  /  AdamW update']):
 im=ax.imshow(np.array(arr,float),aspect='auto',cmap=cmap,vmin=0,vmax=1)
 ax.set_xticks(range(12));ax.set_yticks(range(4),['QKV','Attention out','MLP up','MLP down']);ax.set_title(title,pad=9)
fig.colorbar(im,cax=fig.add_axes([.935,.13,.012,.66]))
fig.text(.45,.035,'Transformer block')
fig.savefig(out/'matrices.png',dpi=165)

# Compare paired results independently of launcher summaries.
runs=[]; all_tr=[]; all_val=[]; pairs=[]; curves=[]; ids=set(); orders=set()
for seed,folder in [(1337,'full'),(42,'seed-42'),(2026,'seed-2026')]:
 root=data/folder
 plan=read(root/'protocol.json')
 runner=protocol['runner'] if seed==1337 else 'de7be7ff125af8ebea425783c645cfe682a509fb9f2e09ef44db08400e28ee0e'
 check(plan['seed']==seed and runner==plan['runner'],seed)
 comparison=read(root/'comparison.json')
 within=None
 series={}
 for a in plan['arms']:
  p=root/a
  cfg=read(p/'config.json')
  check(cfg['arm']==a and cfg['seed']==seed and cfg['runner_sha256']==plan['runner'] and cfg['prediction']==plan['prediction'],p)
  check(all(cfg[k]==ref[k] for k in ref if k not in ('seed','initial_sha256','order_sha256','prediction','runner_sha256')),p)
  if a.startswith('fp8'):
   check(cfg['recipe']==read(full/'fp8/config.json')['recipe'],p)
  rows=list(map(json.loads,(p/'metrics.jsonl').read_text().splitlines()))
  check(all(math.isfinite(z) for r in rows for z in r.values() if isinstance(z,float)),p)
  val=[r for r in rows if r['event']=='val']
  tr=[r for r in rows if r['event']=='train']
  ca=[r for r in rows if r['event']=='calibration']
  check(len(ca)==int(a=='fp8-calibrated') and all(i['optimizer_steps']==0 and i['extra_tokens']==16384 for i in ca),p)
  check([r['step'] for r in val]==list(range(0,4001,250)) and all(r['val_tokens']==1402880 and math.isclose(r['ppl'],math.exp(r['val_loss'])) for r in val),p)
  check([r['step'] for r in tr]==list(range(10,4001,10)) and all(0<=r['norms_above_clip']<=10 for r in tr),p)
  key=(cfg['initial_sha256'],cfg['order_sha256'],val[0]['val_loss'],[r['lr'] for r in tr])
  if within is None:within=key
  check(key==within and all(r['tokens']==r['step']*16384 for r in val+tr),p)
  ids.add(key[0]);orders.add(key[1])
  s=read(p/'summary.json')
  check(all(comparison['results'][a][k]==z for k,z in s.items()) and s['final_val_loss']==val[-1]['val_loss'] and s['steps']==4000 and s['tokens']==65536000,p)
  check(s['extra_tokens']==16384*len(ca) and s['calibration_s']==sum(i['seconds'] for i in ca),p)
  count=sum(r['norms_above_clip'] for r in tr)
  check(count/4000==comparison['results'][a]['fraction_above_clip'],p)
  hit=next(r for r in val if r['val_loss']<=4.5)
  runs.append(dict(seed=seed,**s,ppl=val[-1]['ppl'],above_clip=count,above_clip_pct=count/40,first_4p5_step=hit['step'],wall_to_4p5_s=hit['wall_s']))
  all_tr.extend(dict(seed=seed,arm=a,**r) for r in tr)
  all_val.extend(dict(seed=seed,arm=a,**r) for r in val)
  series[a]=np.array([r['val_loss'] for r in val])
 f,g=series['fp8'],series['fp8-calibrated']
 d=g-f
 check(d[-1]==comparison['calibrated_minus_default'],seed)
 curves.append(d)
 pairs.extend(dict(seed=seed,step=int(t),default_fp8=u,calibrated_fp8=w,delta=w-u) for t,u,w in zip(x,f,g))
 print(seed,d[-1],sum(d[1:]<0),'lower')
check(len(ids)==len(orders)==3 and len(all_tr)==3600 and len(all_val)==153,'coverage')
for name,rows in [('all_runs',runs),('all_validation',all_val),('all_pairs',pairs)]:table(name,rows)
ends=np.array(curves)[:,-1]
print('Follow-up mean',ends[1:].mean(),'both lower',bool((ends[1:]<0).all()),'pooled mean',ends.mean(),'sample SD',ends.std(ddof=1))
plt.close('all')
fig,ax=plt.subplots(figsize=(11,5.6))
fig.subplots_adjust(left=.1,right=.81,top=.76,bottom=.19)
fig.text(.1,.91,'FP8 calibration had mixed effects across seeds',fontsize=19,weight='bold')
fig.text(.1,.835,'Validation loss difference in nats/token   •   calibrated FP8 minus default FP8',fontsize=11)
ax.axhline(0,color='#33475c',lw=1)
for d,col,seed,offset in zip(curves,['#008479','#b04227','#485bb1'],[1337,42,2026],[10,0,-12]):
 ax.plot(x,d,color=col,lw=2,marker='o',ms=4)
 ax.annotate(f'{seed}   {d[-1]:+.5f}',(4000,d[-1]),xytext=(9,offset),textcoords='offset points',color=col,weight='bold',va='center')
ax.set_xlim(0,4000);ax.set_ylim(-.025,.026);ax.set_xlabel('Optimizer step');ax.grid(axis='y',alpha=.18)
fig.text(.10,.045,'Below zero favors calibration. Seed 1337 prompted the follow-up on seeds 42 and 2026.',fontsize=10)
fig.savefig(out/'seeds.png',dpi=165)
