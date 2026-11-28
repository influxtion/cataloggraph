"""Select the browser gate using the deployed int8 model's validation outputs."""
import json
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from cataloggraph.controlled import development
from cataloggraph.portable import features
from cataloggraph.unseen import read
from cataloggraph.metrics import classification
from cataloggraph.benchmark import publish_freeze
from cataloggraph.data import write_json

_,_,valid,y=development()
folder=Path('web/dist/models/accurate-v2')
manifest=json.loads((folder/'manifest.json').read_text())
prob=np.load('artifacts/onnx/accurate-v2/probabilities.npz')
cheap=np.load('experiments/portable-valid.npy');neural=prob['validation'];threshold=manifest['threshold']
full=classification(y,neural,threshold)
grid=[]
for gate in np.unique(np.concatenate(([0.],np.quantile(cheap,np.linspace(0,.95,191))))):
    m=classification(y,np.where(cheap>=gate,neural,0.),threshold)
    grid.append(dict(gate=float(gate),neural_fraction=float(np.mean(cheap>=gate)),**m))
eligible=[r for r in grid if r['f1']>=full['f1']-.005 and r['recall']>=full['recall']-.01]
chosen=min(eligible,key=lambda r:(r['neural_fraction'],-r['f1']))
freeze=dict(rule='minimize neural calls subject to validation F1 loss <= .005 and recall loss <= .01',selected=chosen,full=full,model_sha256=manifest['sha256'])
publish_freeze(Path('experiments/portable-cascade-v1/selection.json'),freeze)
items,labels=read('test');estimator=joblib.load('experiments/portable-gate.joblib')
with threadpool_limits(limits=2):test_cheap=estimator.predict_proba(np.array([features(p) for p in items],dtype=np.float32))[:,1]
gated=np.where(test_cheap>=chosen['gate'],prob['test'],0.)
report=dict(validation=freeze,full=classification(labels,prob['test'],threshold),gated=classification(labels,gated,threshold),
    neural_calls=int(sum(test_cheap>=chosen['gate'])),total=len(labels),calls_saved_fraction=float(np.mean(test_cheap<chosen['gate'])))
config=json.loads(Path('web/dist/gate.json').read_text())
config.update(threshold=chosen['gate'],neural_sha256=manifest['sha256'],protocol='portable-cascade-v1')
write_json('web/dist/gate.json',config)
# Paired left-entity bootstrap of F1 difference, with fixed decisions.
groups={}
for i,(a,b) in enumerate(items):groups.setdefault(a['entity_id'],[]).append(i)
groups=list(groups.values());rng=np.random.default_rng(2026);deltas=[]
def f1(p,idx):
    pred=p[idx]>=threshold;y=labels[idx]==1;tp=int(sum(pred&y));return 2*tp/max(1,2*tp+int(sum(pred&~y))+int(sum(~pred&y)))
for _ in range(2000):
    idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);deltas.append(f1(gated,idx)-f1(prob['test'],idx))
report['paired_f1_delta_95_interval']=np.quantile(deltas,[.025,.975]).tolist()
report['bootstrap_note']='2000 paired draws, left product identity groups; right-side dependence can remain.'
write_json('reports/browser-cascade.json',report)
np.savez_compressed('experiments/portable-cascade-v1/predictions.npz',cheap=test_cheap,neural=prob['test'],gated=gated,labels=labels)
print(json.dumps({k:v for k,v in report.items() if k!='validation'}),flush=True)
