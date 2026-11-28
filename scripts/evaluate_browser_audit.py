"""Report the actual browser runtime, using a frozen validation-only policy."""
import json
from pathlib import Path
import numpy as np
from cataloggraph.unseen import read
from cataloggraph.metrics import classification
from cataloggraph.data import write_json,sha256

policy=json.loads(Path('reports/browser-deployment-selection.json').read_text())
selected=policy['selected'];version=selected['variant'].removeprefix('accurate-')
path=Path(f'experiments/browser-wasm-{version}/test.json')
rows=json.loads(path.read_text());items,labels=read('test')
if len(rows)!=len(labels):raise RuntimeError(f'Browser test incomplete: {len(rows)}/{len(labels)}')
if {r['model'] for r in rows}!={selected['sha256']}:raise ValueError('Model identity mismatch')
neural=np.array([r['probability'] for r in rows]);cheap=np.load('experiments/portable-cascade-v1/predictions.npz')['cheap']
threshold=selected['full']['threshold'];gate=selected['gate']['gate'];kept=cheap>=gate
gated=np.where(kept,neural,0.)
report={'runtime':'ONNX Runtime Web 1.31.1, WASM, one thread, actual browser worker',
        'status':'Validation-selected experimental candidate; this report does not change the released model.',
        'policy':selected,'policy_sha256':sha256('reports/browser-deployment-selection.json'),
        'predictions_sha256':sha256(path),'full':classification(labels,neural,threshold),
        'gated':classification(labels,gated,threshold),'neural_calls':int(sum(kept)),
        'calls_saved_fraction':float(np.mean(~kept)),
        'median_pair_milliseconds':float(np.median([r['milliseconds'] for r in rows])),
        'timing_note':'Per-call wall time, includes tokenization and WASM inference, excludes model loading, gate and HTTP checkpointing; concurrent research jobs ran on this host.'}
groups={}
for i,(a,b) in enumerate(items):groups.setdefault(a['entity_id'],[]).append(i)
groups=list(groups.values());rng=np.random.default_rng(2026);deltas=[]
def f1(p,idx):
    pred=p[idx]>=threshold;y=labels[idx]==1;tp=int(sum(pred&y));return 2*tp/max(1,2*tp+int(sum(pred&~y))+int(sum(~pred&y)))
for _ in range(2000):
    idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);deltas.append(f1(gated,idx)-f1(neural,idx))
report['paired_gate_f1_delta_95_interval']=np.quantile(deltas,[.025,.975]).tolist()
report['bootstrap']='2000 paired left-product-identity resamples; shared right identities can retain dependence.'
write_json('reports/browser-selected-candidate.json',report)
np.savez_compressed(f'experiments/browser-wasm-{version}/evaluated.npz',neural=neural,cheap=cheap,gated=gated,labels=labels)
print(json.dumps(report),flush=True)
