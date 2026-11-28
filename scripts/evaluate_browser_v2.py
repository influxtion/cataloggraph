"""Audit the released v0.2 policy without refitting its native-selected thresholds."""
import json
from pathlib import Path
import numpy as np
from cataloggraph.unseen import read
from cataloggraph.metrics import classification
from cataloggraph.data import write_json,sha256

rows=json.loads(Path('experiments/browser-wasm-v2/test.json').read_text())
items,y=read('test')
assert len(rows)==len(y)==4500
manifest=json.loads(Path('web/dist/models/accurate-v2/manifest.json').read_text())
assert {r['model'] for r in rows}=={manifest['sha256']}
native=json.loads(Path('reports/browser-cascade.json').read_text())
threshold=native['full']['threshold'];gate=native['validation']['selected']['gate']
p=np.array([r['probability'] for r in rows]);cheap=np.load('experiments/portable-cascade-v1/predictions.npz')['cheap']
kept=cheap>=gate;gated=np.where(kept,p,0.)
result={'runtime':'ONNX Runtime Web 1.31.1 WASM, one thread','model_sha256':manifest['sha256'],
    'policy':'Released v0.2 policy, native-validation selected; unchanged for browser test.',
    'threshold':threshold,'gate_threshold':gate,'full':classification(y,p,threshold),'gated':classification(y,gated,threshold),
    'neural_calls':int(sum(kept)),'calls_saved_fraction':float(np.mean(~kept)),
    'inputs_sha256':sha256('web/dist/audit-local-data.json'),'predictions_sha256':sha256('experiments/browser-wasm-v2/test.json'),
    'native_wasm_max_probability_difference':float(abs(p-np.load('artifacts/onnx/accurate-v2/probabilities.npz')['test']).max()),
    'median_pair_milliseconds':float(np.median([r['milliseconds'] for r in rows])),
    'timing_note':'Concurrent research workloads; tokenization and WASM inference only. Do not compare this wall time to the native CPU benchmark.'}
write_json('reports/browser-wasm-v2.json',result)
print(json.dumps(result,indent=2))
