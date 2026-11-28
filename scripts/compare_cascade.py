"""Freeze a cheap rejection gate on validation, then replay existing held-out scores."""
import json
from pathlib import Path
import numpy as np
from cataloggraph.controlled import development
from cataloggraph.data import write_json
from cataloggraph.metrics import classification
from cataloggraph.benchmark import publish_freeze

_,_,valid,y=development()
folder=Path('models/unseen-roberta')
cheap=np.load(folder/'fast-valid.npy');neural=np.load(folder/'cross-valid.npy')
threshold=json.loads((folder/'selection.json').read_text())['threshold']
full=classification(y,neural,threshold)
grid=[]
for gate in np.unique(np.concatenate(([0.],np.quantile(cheap,np.linspace(0,.95,191))))):
    p=np.where(cheap>=gate,neural,0.)
    metrics=classification(y,p,threshold)
    grid.append(dict(gate=float(gate),neural_fraction=float(np.mean(cheap>=gate)),**metrics))
eligible=[r for r in grid if r['f1']>=full['f1']-.005 and r['recall']>=full['recall']-.01]
chosen=min(eligible,key=lambda r:(r['neural_fraction'],-r['f1']))
protocol=dict(selection='fewest neural calls with validation F1 loss <= .005 and recall loss <= .01 relative to frozen RoBERTa',
    source='models/unseen-roberta',full_validation=full,chosen=chosen,
    test_status='Previously evaluated WDC Products test; validation-only gate selection',grid=grid)
publish_freeze(Path('experiments/cascade-v1/selection.json'),protocol)
scores=np.load('data/cache/predictions/unseen.npz')
print('Stored score arrays: '+str(scores.files),flush=True)
test_y=scores['labels'];test_cheap=scores['gbdt'];test_neural=scores['cross']
gated=np.where(test_cheap>=chosen['gate'],test_neural,0.)
report=dict(protocol=protocol,full=classification(test_y,test_neural,threshold),
    gated=classification(test_y,gated,threshold),neural_calls=int(sum(test_cheap>=chosen['gate'])),
    total_pairs=len(test_y),calls_saved_fraction=float(np.mean(test_cheap<chosen['gate'])))
write_json('reports/cascade-controlled.json',report)
print(json.dumps({k:v for k,v in report.items() if k!='protocol'}),flush=True)
