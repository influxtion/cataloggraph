"""Plot measured native accuracy, neural-call count and wall time."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

read=lambda p:json.loads(Path(p).read_text())
cascade=read('reports/browser-cascade.json');runtime=read('reports/browser-runtime.json');original=read('reports/unseen-test.json')['pair']['methods']['cross']
fig,axes=plt.subplots(1,3,figsize=(12,4.1));fig.patch.set_facecolor('#f6f8f7')
colors=['#486277','#176449','#39a47a']
panels=[('Matching quality','F1 (%)',['FP32','INT8','INT8 + gate'],[100*original['f1'],100*cascade['full']['f1'],100*cascade['gated']['f1']],(0,100)),
        ('Neural work','Calls / 4,500 test pairs',['Full model','With gate'],[4500,cascade['neural_calls']],(0,5200)),
        ('Measured CPU time','Seconds / 512 sampled pairs',['FP32','INT8 + gate'],[runtime['median_fp32_seconds'],runtime['median_cascade_seconds']],(0,115))]
for ax,(title,ylabel,labels,values,ylim) in zip(axes,panels):
    ax.set_facecolor('#f6f8f7');bars=ax.bar(labels,values,color=colors[:len(values)],width=.62)
    ax.set_title(title,loc='left',fontweight='bold',fontsize=12,pad=15);ax.set_ylabel(ylabel,color='#53675e');ax.set_ylim(*ylim)
    ax.spines[['top','right','left']].set_visible(False);ax.spines['bottom'].set_color('#b8c8bf');ax.tick_params(axis='both',length=0,labelsize=9)
    ax.grid(axis='y',color='#dbe4df',linewidth=.6);ax.set_axisbelow(True)
    for bar,value in zip(bars,values):ax.text(bar.get_x()+bar.get_width()/2,value+ylim[1]*.025,f'{value:,.2f}' if ylabel.startswith('F1') else f'{value:,.0f}' if ylabel.startswith('Calls') else f'{value:,.1f}',ha='center',fontweight='bold',fontsize=10)
fig.suptitle('CatalogGraph · Native CPU optimization',x=.055,ha='left',fontweight='bold',fontsize=17,color='#172b27')
fig.text(.055,.025,'Quality: WDC Products, 4,500 unseen-identity pairs. Timing: 512 fixed pairs, median of 3 runs, 2 CPU threads.\nResident models; includes features, tokenization and scoring. Excludes loading, retrieval, browser download and HTTP.',fontsize=8,color='#53675e')
fig.tight_layout(rect=[.03,.15,1,.92]);out=Path('reports/figures');out.mkdir(exist_ok=True)
for extension in ['png','svg']:fig.savefig(out/f'browser-optimization.{extension}',dpi=170,facecolor=fig.get_facecolor())
plt.close(fig)
