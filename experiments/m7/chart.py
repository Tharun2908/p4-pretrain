import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
def read(name):
    with (p/name).open() as f:
        return list(csv.DictReader(f))
r=read('step114/ranks.csv')
s=read('step113/runs.csv')
fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
fig.suptitle('GPT-125M   /   Two B200s   •   Eager BF16 DDP   •   Batch 16 per GPU',fontsize=15,color='#142e46')
for ax in axes:
    ax.spines[['top','right']].set_visible(False)
    ax.set_xticks(range(4),['25','50','100','250'])
    ax.set_xlabel('Bucket cap (MiB)')
    ax.grid(axis='y',alpha=.2)
    ax.set_axisbelow(True)
for ax,key,title,high in zip(axes,['kernel_pct','outside_kernel_ms'],['NCCL overlap with compute (%)','NCCL outside compute (ms/step)'],[95,.8]):
    for i,c in enumerate(['#173f60','#008573']):
        ax.bar([j+(i-.5)*.37 for j in range(4)],[float(row[key]) for row in r[i::2]],.35,label=f'Rank {i}',color=c)
    ax.set_title(title)
    ax.set_ylim(0,high)
axes[0].legend(frameon=False,ncol=2,loc='upper right',fontsize=9)
a=axes[2]
a.set_title('Paired throughput change (%)')
a.axhline(0,color='#173f60',lw=1)
from statistics import median
for i in range(1,4):
    v=[float(row['paired_pct']) for row in s[4*i:4*i+4]]
    a.scatter([i-.12,i-.04,i+.04,i+.12],v,color='#008573',label='Round' if i==1 else None)
    a.plot([i-.25,i+.25],[median(v)]*2,color='#ba4b21',lw=3,label='Median' if i==1 else None)
a.text(0,.15,'Base',ha='center')
a.set_xlim(-.45,3.5)
a.set_ylim(-3,3.5)
a.legend(frameon=False,ncol=2,fontsize=9)
fig.savefig(p/'ddp.png',dpi=150)
