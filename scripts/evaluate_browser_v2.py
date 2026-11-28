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
original=json.loads(Path('reports/unseen-test.json').read_text())['pair']['methods']['gbdt']
feature=np.load('data/cache/predictions/unseen.npz')['gbdt']>=original['threshold']
portable=json.loads(Path('reports/portable-classifier.json').read_text())['test']
portable_pred=cheap>=portable['threshold']
groups={}
for i,(a,b) in enumerate(items):groups.setdefault(a['entity_id'],[]).append(i)
groups=list(groups.values());rng=np.random.default_rng(2026);gain=[];portable_gain=[];gate_change=[]
def f1(pred,index):
    truth=y[index]==1;pred=pred[index];tp=int(sum(pred&truth));return 2*tp/max(1,2*tp+int(sum(pred&~truth))+int(sum(~pred&truth)))
for _ in range(2000):
    index=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
    gain.append(f1(gated>=threshold,index)-f1(feature,index))
    portable_gain.append(f1(gated>=threshold,index)-f1(portable_pred,index))
    gate_change.append(f1(gated>=threshold,index)-f1(p>=threshold,index))
result['paired_browser_vs_feature_f1']={'baseline':'Original GBDT','delta':result['gated']['f1']-original['f1'],'interval_95':np.quantile(gain,[.025,.975]).tolist()}
result['paired_browser_vs_portable_f1']={'baseline':'Stronger portable 220-tree classifier','delta':result['gated']['f1']-portable['f1'],'interval_95':np.quantile(portable_gain,[.025,.975]).tolist()}
result['paired_gate_vs_full_f1']={'delta':result['gated']['f1']-result['full']['f1'],'interval_95':np.quantile(gate_change,[.025,.975]).tolist()}
result['bootstrap']='2000 paired left-product-identity resamples, seed 2026. Shared right identities can retain dependence.'
write_json('reports/browser-wasm-v2.json',result)
print(json.dumps(result,indent=2))
