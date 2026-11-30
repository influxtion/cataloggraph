"""Export the fixed noisy-review comparison, including the unsuccessful category."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]
report=json.loads((root/'reports/repair-study.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(11,4.6))
methods=['random','score','impact','support-risk']
for ax,category in zip(axes,['camera','notebook']):
    data=report['categories'][category]
    values=[data['methods'][m]['false_pairs'] for m in methods]
    bars=ax.bar(['Random','Score','Impact','Selected\nsupport'],values,color=['#a7b7b2']*3+['#14735c'])
    ax.axhline(data['initial_false_pairs'],color='#b75e39',linestyle='--',label='Before audit')
    for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+data['initial_false_pairs']*.02,f'{value:,}',ha='center')
    ax.set_ylim(0,data['initial_false_pairs']*1.17)
    ax.set_title(category.title()+(' · no reliable win' if category=='camera' else ' · beats random and score'))
    ax.set_ylabel('False group relationships, pooled over 20 runs')
    ax.legend(frameon=False,loc='upper right')
fig.suptitle('Repairing mistaken merges at the same additional review budget',fontsize=15,y=.98)
fig.text(.5,.02,'512 initial judgments + 96 audit judgments per run · 3% independent synthetic reviewer errors\nSelected policy frozen before evaluation. No statistically clear win over impact-only in either catalog.',ha='center',fontsize=9)
fig.tight_layout(rect=(0,.11,1,.93))
fig.savefig(root/'reports/repair-comparison.png',dpi=180)
fig.savefig(root/'reports/repair-comparison.svg')
