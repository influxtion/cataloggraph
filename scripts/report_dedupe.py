"""Compare the frozen Dedupe selection with the released browser pipeline."""
import json
from pathlib import Path
import numpy as np
from cataloggraph.unseen import read,entities

root=Path(__file__).resolve().parents[1]
load=lambda name:json.loads((root/name).read_text(encoding='utf8'))
report=load('reports/dedupe-comparison.json');browser=load('reports/browser-wasm-v2.json')
train,_=read('train');valid,v=read('valid');pairs,y=read('test');known=entities(train)
mask=np.array([all(r['entity_id'] not in known for r in p) for p in valid]);v=v[mask]
left=np.array([a['entity_id'] for a,b in pairs]);folder=root/'experiments/dedupe-v1'
np.savez_compressed(folder/'labels.npz',test=y,valid=v,left_entity=left)
selected=report['selected'];dedupe=np.load(folder/(selected+'-test.npy'))>=report['test'][selected]['threshold']
cheap=np.load(root/'experiments/portable-cascade-v1/predictions.npz')['cheap']
neural=np.array([r['probability'] for r in load('experiments/browser-wasm-v2/test.json')])
deployed=(cheap>=browser['gate_threshold'])&(neural>=browser['threshold'])
_,groups=np.unique(left,return_inverse=True);n=int(groups.max())+1
def counts(pred):return np.stack([np.bincount(groups,weights=(pred&(y==1)),minlength=n),np.bincount(groups,weights=(pred&(y==0)),minlength=n),np.bincount(groups,weights=(~pred&(y==1)),minlength=n)],axis=1)
a,b=counts(deployed),counts(dedupe);rng=np.random.default_rng(20261129);deltas=[]
def f1(c):return 2*c[0]/max(1,2*c[0]+c[1]+c[2])
for _ in range(10000):
 idx=rng.integers(0,n,n);deltas.append(f1(a[idx].sum(0))-f1(b[idx].sum(0)))
report['browser_comparison']={'browser_f1':browser['gated']['f1'],'dedupe_f1':report['test'][selected]['f1'],'delta':f1(a.sum(0))-f1(b.sum(0)),'paired_left_entity_bootstrap_95':np.quantile(deltas,[.025,.975]).tolist(),'draws':10000,'seed':20261129,'scope':'Paired resampling of left product identities. Shared right-side identities can retain dependence. Previously observed test, not blind.'}
(root/'reports/dedupe-comparison.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
lines=['# Matched-data Dedupe comparison','','Dedupe 3.0.3 was trained through its public API on the identical 19,835 training pairs. Three title representations were selected by average precision on 1,569 strict unseen validation pairs; each decision threshold maximized validation F1. A separate job evaluated the frozen settings on all 4,500 test pairs, including 500 positives. The test had been observed in earlier project work.','','| Model | Test F1 | Precision | Recall | Average precision |','|---|---:|---:|---:|---:|']
for name,m in report['test'].items():lines.append(f"| Dedupe {name}{' (validation-selected)' if name==selected else ''} | {m['f1']:.2%} | {m['precision']:.2%} | {m['recall']:.2%} | {m['average_precision']:.2%} |")
for name,m in [('Portable feature classifier',load('reports/portable-classifier.json')['test']),('Released browser cascade',browser['gated'])]:lines.append(f"| {name} | {m['f1']:.2%} | {m['precision']:.2%} | {m['recall']:.2%} | {m['average_precision']:.2%} |")
c=report['browser_comparison'];lo,hi=c['paired_left_entity_bootstrap_95'];lines+=['',f"Browser minus validation-selected Dedupe: **{c['delta']*100:+.2f} F1 points**, paired 95% interval **[{lo*100:+.2f}, {hi*100:+.2f}]** from 10,000 left-product-identity resamples. Right-side dependencies can remain.",'','This is a fixed-pair scoring comparison. It does not compare learned blocking, active label acquisition, complete catalog clustering, infrastructure cost or the commercial Dedupe.io product. Dedupe targets structured record linkage; these difficult product titles favor different representations. Three configurations are not exhaustive tuning. No claim of superiority across workloads follows.','','Dedupe scores were produced on a GitHub-hosted Linux CPU runner. Browser scores were produced locally in WebAssembly; their timings are not hardware-matched and are not compared. All configurations, settings hashes, validation selections and predictions are retained.','','[Protocol](dedupe-protocol.json) · [Raw report](dedupe-comparison.json) · [Dedupe API](https://docs.dedupe.io/en/latest/API-documentation.html)','']
if report.get('workflow_run_url'):lines += [report.get('infrastructure_note',''),'',f"[Completed workflow and frozen source]({report['workflow_run_url']})",'']
(root/'reports/dedupe-study.md').write_bytes('\n'.join(lines).encode('utf8'))
print(json.dumps(c))
