"""Measured CPU comparison of full FP32 matching and the deployed browser cascade.

Same 512 seeded pairs, same CPU thread allowance, fresh features/tokenization,
resident weights, alternating execution order across three repetitions.
"""
import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import torch
import onnxruntime as ort
from threadpoolctl import threadpool_limits
from cataloggraph.models import CrossScorer,canonical_pair
from cataloggraph.portable import features
from cataloggraph.unseen import read
from cataloggraph.data import write_json

torch.set_num_threads(2)
items,labels=read('test');rng=np.random.default_rng(2026)
indices=rng.choice(len(items),512,replace=False);sample=[items[i] for i in indices]
model=CrossScorer.load('models/unseen-roberta/cross',device='cpu')
gate=joblib.load('experiments/portable-gate.joblib')
gate_config=json.loads(Path('web/dist/gate.json').read_text())
options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
session=ort.InferenceSession('artifacts/onnx/accurate-v2/model-int8-channel.onnx',sess_options=options,providers=['CPUExecutionProvider'])
def baseline(pairs):return model.predict_proba(pairs,batch_size=16)
def optimized(pairs):
    with threadpool_limits(limits=2):
        scores=gate.predict_proba(np.array([features(p) for p in pairs],dtype=np.float32))[:,1]
    out=np.zeros(len(pairs),dtype=np.float32)
    for i in np.flatnonzero(scores>=gate_config['threshold']):
        t=model.tokens([canonical_pair(pairs[i])])
        z=session.run(None,{k:t[k].numpy() for k in ['input_ids','attention_mask']})[0]
        out[i]=1/(1+np.exp(np.clip(z[0,0]-z[0,1],-80,80)))
    return out
baseline(sample[:8]);optimized(sample[:8])
runs=[]
expected=np.load('experiments/portable-cascade-v1/predictions.npz')['gated'][indices]
reference=np.load('data/cache/predictions/unseen.npz')['cross'][indices]
for repeat in range(3):
    row={}
    for name,fn in ([('fp32',baseline),('cascade',optimized)] if repeat%2==0 else [('cascade',optimized),('fp32',baseline)]):
        start=time.perf_counter();p=fn(sample);row[name+'_seconds']=time.perf_counter()-start
        error=float(abs(p-(reference if name=='fp32' else expected)).max())
        row[name+'_max_probability_error']=error
        if error>1e-3:raise ValueError('Runtime scores differ from evaluated outputs: '+str((name,error)))
    runs.append(row);print(json.dumps(row),flush=True)
base=float(np.median([r['fp32_seconds'] for r in runs]));fast=float(np.median([r['cascade_seconds'] for r in runs]))
report=dict(sample_pairs=len(sample),test_pairs=4500,sampling='512 distinct test pairs selected with numpy RNG seed 2026',
    sample_positive=int(sum(labels[indices])),threads=2,repetitions=3,runs=runs,
    median_fp32_seconds=base,median_cascade_seconds=fast,speedup=base/fast,
    fp32_pairs_per_second=len(sample)/base,cascade_pairs_per_second=len(sample)/fast,
    includes=['fresh feature construction','cheap gate','tokenization','neural scoring'],
    excludes=['model loading','catalog retrieval','browser download','HTTP'],
    baseline_batch_size=16,cascade_neural_batch_size=1,
    platform=platform.platform(),torch=torch.__version__,onnxruntime=ort.__version__,
    neural_model_sha256=gate_config['neural_sha256'])
write_json('reports/browser-runtime.json',report)
print(json.dumps(report),flush=True)
