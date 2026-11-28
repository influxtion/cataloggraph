"""Plot all four frozen ranking methods on both transfer categories."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

data=json.loads(Path('reports/transfer-review.json').read_text())
styles={'bm25':('BM25','#8e9da5'),'model_code':('Model code','#ad8049'),'cheap':('Fast classifier','#3879aa'),'cascade':('Neural cascade','#137451')}
fig,axes=plt.subplots(1,2,figsize=(10,4.8));fig.patch.set_facecolor('#f6f8f7')
for ax,(category,result) in zip(axes,data['categories'].items()):
    ax.set_facecolor('#f6f8f7')
    for key,(label,color) in styles.items():
        curve=result['rankers'][key]['review_curve'];x=[0]+[p['reviews'] for p in curve];y=[0]+[p['useful_merges'] for p in curve]
        ax.plot(x,y,marker='o',color=color,label=label,linewidth=2,markersize=4)
    ax.set_title(f'{category.title()} · {result["records"]:,} listings',loc='left',fontweight='bold')
    ax.set(xlim=(0,535),ylim=(0,535),xlabel='Reviewed pairs',ylabel='Correct merges');ax.set_xticks([0,128,256,384,512]);ax.set_yticks([0,128,256,384,512])
    ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.legend(frameon=False,fontsize=9,loc='upper left')
fig.suptitle('Useful matches under a fixed review budget',x=.06,ha='left',fontweight='bold',fontsize=16)
fig.text(.06,.025,'ALASKA camera / notebook. All models and thresholds frozen on WDC; no target-label tuning.\nSimulation assumes a perfect reviewer and skips pairs already connected by confirmed matches. Lines join measured budgets.\nNative INT8 v2 cascade; these are correct reviewed merges, not automatic clustering accuracy or a user study.',fontsize=8,color='#53675e')
fig.tight_layout(rect=[.02,.17,1,.94]);out=Path('reports/figures');out.mkdir(exist_ok=True)
for ext in ['png','svg']:fig.savefig(out/f'transfer-review.{ext}',dpi=170,facecolor=fig.get_facecolor())
