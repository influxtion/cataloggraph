"""Separate backend conversion, quantization and gating under one timing protocol."""
import argparse,json,platform,time
from pathlib import Path
import joblib
import numpy as np
import torch
import onnxruntime as ort
from threadpoolctl import threadpool_limits
from cataloggraph.models import CrossScorer,canonical_pair
from cataloggraph.portable import features
from cataloggraph.unseen import read
from cataloggraph.data import write_json,sha256

parser=argparse.ArgumentParser();parser.add_argument('--wait-for-controlled',action='store_true');parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
if args.wait_for_controlled:
    print('Waiting for all controlled GPU experiments to finish.',flush=True)
    while not Path('reports/controlled-neural.json').exists():time.sleep(20)
torch.set_num_threads(2)
items,y=read('test');indices=np.random.default_rng(2026).choice(len(items),512,replace=False)
if args.verify_only:indices=indices[:8]
pairs=[items[i] for i in indices]
model=CrossScorer.load('models/unseen-roberta/cross',device='cpu')
gate=joblib.load('experiments/portable-gate.joblib')
config=json.loads(Path('reports/browser-cascade.json').read_text());threshold=config['validation']['selected']['gate']
options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
fp_path='artifacts/onnx/accurate-v3/model.onnx'
int_path='artifacts/onnx/accurate-v2/model-int8-channel.onnx'
fp=ort.InferenceSession(fp_path,sess_options=options,providers=['CPUExecutionProvider'])
quant=ort.InferenceSession(int_path,sess_options=options,providers=['CPUExecutionProvider'])
reference=np.load('data/cache/predictions/unseen.npz')['cross'][indices]
int_reference=np.load('artifacts/onnx/accurate-v2/probabilities.npz')['test'][indices]
gate_reference=np.load('experiments/portable-cascade-v1/predictions.npz')['gated'][indices]
def onnx_score(session,filtered=False):
    selected=np.arange(len(pairs))
    if filtered:
        with threadpool_limits(limits=2):cheap=gate.predict_proba(np.array([features(p) for p in pairs],dtype=np.float32))[:,1]
        selected=np.flatnonzero(cheap>=threshold)
    result=np.zeros(len(pairs))
    for i in selected:
        t=model.tokens([canonical_pair(pairs[i])]);z=session.run(None,{k:t[k].numpy() for k in ['input_ids','attention_mask']})[0]
        result[i]=1/(1+np.exp(np.clip(z[0,0]-z[0,1],-80,80)))
    return result
methods={'pytorch_fp32':lambda:model.predict_proba(pairs,batch_size=16),'onnx_fp32':lambda:onnx_score(fp),'onnx_int8':lambda:onnx_score(quant),'onnx_int8_gate':lambda:onnx_score(quant,True)}
expected={'pytorch_fp32':reference,'onnx_fp32':reference,'onnx_int8':int_reference,'onnx_int8_gate':gate_reference}
# Warm each implementation on the same complete sample; warm-up is not timed.
for name,fn in methods.items():
    p=fn();error=float(abs(p-expected[name]).max())
    if error>1e-3:raise ValueError(f'{name} does not reproduce evaluated scores: {error}')
    print('Warm-up verified: '+name,flush=True)
if args.verify_only:raise SystemExit(0)
runs=[]
for repeat in range(3):
    order=list(methods);order=order if repeat%2==0 else order[::-1];run={'order':order}
    for name in order:
        start=time.perf_counter();p=methods[name]();elapsed=time.perf_counter()-start
        error=float(abs(p-expected[name]).max())
        if error>1e-3:raise ValueError(f'Prediction drift: {name} {error}')
        run[name]={'seconds':elapsed,'max_probability_error':error};print(repeat,name,elapsed,flush=True)
    runs.append(run)
medians={name:float(np.median([r[name]['seconds'] for r in runs])) for name in methods}
report={'sample_pairs':512,'seed':2026,'sample_positive':int(sum(y[indices])),'threads':2,'repetitions':3,'runs':runs,'median_seconds':medians,
    'combined_speedup':medians['pytorch_fp32']/medians['onnx_int8_gate'],'quantization_speedup_same_backend':medians['onnx_fp32']/medians['onnx_int8'],
    'gate_speedup_same_model':medians['onnx_int8']/medians['onnx_int8_gate'],
    'includes':['fresh features for gated arm','tokenization','model scoring'],'excludes':['model loading','retrieval','browser','HTTP'],
    'batch_sizes':{'pytorch_fp32':16,'all_onnx':1},'runtime':{'torch':torch.__version__,'onnxruntime':ort.__version__,'platform':platform.platform()},
    'fp32_onnx_sha256':sha256(fp_path),'int8_onnx_sha256':sha256(int_path),'gate_threshold':threshold,
    'load_note':'Started after the nine-run GPU experiment report existed; unrelated operating-system work may still occur.'}
write_json('reports/runtime-ablation.json',report);print(json.dumps(report),flush=True)
