"""Choose deployment using complete browser validation, before its test report."""
import json
from pathlib import Path
import numpy as np
from cataloggraph.controlled import development
from cataloggraph.metrics import classification,operating_threshold
from cataloggraph.benchmark import publish_freeze
from cataloggraph.data import write_json
_,_,_,labels=development();cheap=np.load('experiments/portable-valid.npy');candidates=[]
for version in ['v2','v3']:
    rows=json.loads(Path(f'experiments/browser-wasm-{version}/validation.json').read_text())
    manifest=json.loads(Path(f'web/dist/models/accurate-{version}/manifest.json').read_text())
    if len(rows)!=len(labels):raise RuntimeError('Validation incomplete: '+version)
    if {r['model'] for r in rows}!={manifest['sha256']}:raise ValueError('Model identity mismatch')
    p=np.array([r['probability'] for r in rows]);threshold=operating_threshold(labels,p)
    full=classification(labels,p,threshold);grid=[]
    for gate in np.unique(np.concatenate(([0.],np.quantile(cheap,np.linspace(0,.95,191))))):
        metrics=classification(labels,np.where(cheap>=gate,p,0.),threshold)
        grid.append({'gate':float(gate),'neural_fraction':float(np.mean(cheap>=gate)),**metrics})
    eligible=[r for r in grid if r['f1']>=full['f1']-.005 and r['recall']>=full['recall']-.01]
    selected_gate=min(eligible,key=lambda r:(r['neural_fraction'],-r['f1']))
    candidates.append({'variant':'accurate-'+version,'sha256':manifest['sha256'],'full':full,'gate':selected_gate})
selected=max(candidates,key=lambda r:r['full']['average_precision'])
result={'selection':'Highest complete WebAssembly validation AP; classification threshold maximizes validation F1; gate minimizes neural calls with validation F1 loss <= .005 and recall loss <= .01.',
        'test_status':'Previously observed WDC test; variant and operating policy selected exclusively on browser validation.',
        'candidates':candidates,'selected':selected}
publish_freeze(Path('experiments/browser-deployment-v1/selection.json'),result)
write_json('reports/browser-deployment-selection.json',result);print(json.dumps(result),flush=True)
