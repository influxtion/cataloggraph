"""Render every controlled run and validation-selected ensemble without cherry-picking."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

r=json.loads(Path('reports/controlled-neural.json').read_text())
names={'roberta':'Plain RoBERTa','ditto':'Ditto deletion-MixDA adaptation','identifier':'Identifier evidence prefix'}
chosen=r['trials'][r['selection']];ensemble=r['ensembles'][r['ensemble_selection']]
lines=['# Controlled neural comparison','',
f"The checkpoint selected by validation average precision was **{r['selection']}**, with **{chosen['f1']:.2%} test F1** and **{chosen['average_precision']:.2%} test AP**. The validation-selected **{r['ensemble_selection']}** ensemble achieved **{ensemble['f1']:.2%} F1**, requiring {ensemble['model_count']} model passes. These research models are separate from the deployed INT8 browser model.",'',
'All nine runs used the same pretrained RoBERTa backbone, 19,835 training pairs, six epochs, optimizer, paired seeds 17/41/73, canonical pair orientation, and a 192-token limit. Checkpoints maximize AP on 1,569 validation pairs whose product identities are absent from training. Thresholds maximize F1 on that validation set. The test has 4,500 pairs and 500 positives with identities absent from both training and validation. It was previously observed in the project: this is a controlled replication, not a new blind test.','',
'The identifier arm prepends shared and per-listing alphanumeric title tokens; it uses no target labels, external product lookup, or additional training examples. The Ditto arm interpolates CLS representations of original and deletion-augmented inputs with Beta(0.8, 0.8) weights, following the [authors’ implementation](https://github.com/megagonlabs/ditto/blob/master/ditto_light/ditto.py). It uses two encoder passes, so equal examples and epochs do not mean equal compute. This adaptation omits the full paper’s training schedule and other enhancements. It is not a claim to reproduce or beat published Ditto results.','',
'## All seeds','',
'| Method | Seed | Validation AP | Test F1 | Test AP | Training minutes |','|---|---:|---:|---:|---:|---:|']
for key,m in r['trials'].items():
    arm,seed=key.rsplit('-',1);lines.append(f"| {names[arm]} | {seed} | {m['validation']['average_precision']:.2%} | {m['f1']:.2%} | {m['average_precision']:.2%} | {m['training']['seconds']/60:.1f} |")
lines+=['','| Method | Mean F1 | Sample SD | Mean AP |','|---|---:|---:|---:|']
for arm,m in r['methods'].items():
    ap=np.mean([r['trials'][f'{arm}-{s}']['average_precision'] for s in m['seeds']]);lines.append(f"| {names[arm]} | {m['mean_f1']:.2%} | {m['sd_f1']*100:.2f} points | {ap:.2%} |")
lines+=['','Three seeds give a limited estimate of training variability. They do not establish population-level significance. The fixed seed-17 comparisons below use 2,000 paired bootstrap resamples over left-side product identities; shared right-side identities can retain dependence.','',
'| Identifier arm compared with | F1 delta | Paired 95% interval |','|---|---:|---:|']
for base in ['roberta','ditto']:
    m=r['identifier_vs_'+base];lo,hi=m['paired_95_interval'];lines.append(f"| {names[base]} | {m['f1_delta']*100:+.2f} points | [{lo*100:+.2f}, {hi*100:+.2f}] |")
lines+=['','## Predeclared probability ensembles','',
'These arithmetic probability means and the validation-AP selection rule were fixed before the new test predictions were computed. Every ensemble is shown, including those that were not selected. More model passes incur additional inference cost.','',
'| Ensemble | Validation AP | Test F1 | Test AP | Model passes |','|---|---:|---:|---:|---:|']
for name,m in r['ensembles'].items():lines.append(f"| {name} | {m['validation']['average_precision']:.2%} | {m['f1']:.2%} | {m['average_precision']:.2%} | {m['model_count']} |")
hours=sum(m['training']['seconds'] for m in r['trials'].values())/3600
lines+=['',f'All nine runs consumed {hours:.2f} measured training hours on the local RTX 4060 Laptop GPU. Cloud training spend was $0. This excludes the earlier retrieval and deployed-browser training runs, evaluation, and artifact transfer.','',
'## Reproduce','',
'```sh','python -m cataloggraph.controlled train','python scripts/train_identifier.py','python scripts/evaluate_controlled.py','python scripts/report_controlled.py','```','',
'Use a separate checkout/run directory to avoid overwriting the published experiment. [All trained checkpoints](https://github.com/influxtion/cataloggraph/releases/tag/controlled-checkpoints-v1) are published with [SHA-256 manifests](controlled-artifacts.json). The numerical evidence release includes predictions, selection records and training histories. [Machine-readable results](controlled-neural.json) retain confusion counts and every threshold.','']
Path('reports/controlled-study.md').write_text('\n'.join(lines),encoding='utf-8')
fig,ax=plt.subplots(figsize=(8,4.7));fig.patch.set_facecolor('#f6f8f7');ax.set_facecolor('#f6f8f7')
for i,(arm,m) in enumerate(r['methods'].items()):
    vals=[r['trials'][f'{arm}-{s}']['f1']*100 for s in m['seeds']]
    ax.scatter([i-.08,i,i+.08],vals,color=['#3879aa','#ae824c','#137451'][i],s=45,zorder=3)
    ax.errorbar(i,m['mean_f1']*100,yerr=m['sd_f1']*100,fmt='_',markersize=25,color='#172b27',capsize=7)
ax.set_xticks(range(3),['Plain RoBERTa','Ditto MixDA adaptation','Identifier evidence']);ax.set_ylabel('Test F1 (%)');ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.2)
ax.set_title('Matched training examples and epochs · all three seeds',loc='left',fontweight='bold',pad=18)
fig.text(.1,.025,'Points: seeds 17, 41, 73. Bars: mean ± sample SD, not confidence intervals.\nDitto uses an extra encoder pass; previously observed test. These research models are not the browser release.',fontsize=8,color='#53675e')
fig.tight_layout(rect=[0,.12,1,1])
for ext in ['png','svg']:fig.savefig(Path('reports/figures')/f'controlled-neural.{ext}',dpi=170,facecolor=fig.get_facecolor())
print('Rendered all controlled results.')
