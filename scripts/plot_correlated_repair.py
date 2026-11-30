"""Plot all domains and error mechanisms without suppressing unfavorable cells."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

root=Path(__file__).resolve().parents[1]
r=json.loads((root/'reports/repair-correlated-study.json').read_text())
fig,axes=plt.subplots(3,3,figsize=(12,9))
colors=['#73808c','#4175a8','#208267']
for i,category in enumerate(['camera','notebook','monitor']):
    for j,(mode,title) in enumerate([('independent','Independent errors'),('pair-shared','Shared pair misconception'),('source-shared','Shared source misconception')]):
        key=f'{category}/{mode}';v=r['by_cell'][key];best=r['posthoc_strongest_baseline_by_cell'][key];ax=axes[i,j]
        values=[v['baseline_false_pairs'],best['baseline_false_pairs'],v['candidate_false_pairs']]
        ax.bar(range(3),values,color=colors,width=.65)
        for x,value in enumerate(values):ax.text(x,value+max(values+[1])*.035,f'{value:,}',ha='center',fontsize=10)
        ax.set_ylim(0,max(values+[1])*1.3);ax.set_xticks([]);ax.spines[['top','right']].set_visible(False)
        ax.set_title(f'{category.title()} · {title}',fontsize=11,pad=12)
        ax.text(.5,-.1,f"Candidate true-pair retention: {100*v['candidate_true_retention']:.2f}%",transform=ax.transAxes,ha='center',fontsize=9)
        if j==0:ax.set_ylabel('False relationships remaining')
fig.suptitle('Repair under correlated reviewer mistakes',fontsize=20,y=.98)
fig.legend(handles=[Patch(color=c,label=l) for c,l in zip(colors,['Frozen strongest baseline','Best test-cell baseline (post-hoc)','Frozen alternative-pair policy'])],loc='upper center',bbox_to_anchor=(.5,.945),ncol=3,frameon=False,fontsize=10)
fig.text(.5,.02,'Each panel sums 20 paired simulations. At most 96 audit judgments; 3% marginal error.\nSynthetic misconceptions and public catalog labels do not establish real-human or merchant outcomes.',ha='center',fontsize=10,color='#394653')
fig.subplots_adjust(top=.87,bottom=.12,hspace=.5,wspace=.3)
for ext in ['png','svg']:fig.savefig(root/f'reports/repair-correlated-comparison.{ext}',dpi=170,bbox_inches='tight')
print('Saved correlated repair comparison in PNG and SVG.')
