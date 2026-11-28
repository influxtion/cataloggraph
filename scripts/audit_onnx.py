"""Check export equivalence and quantization's batch-dependent score drift."""
import json
import time
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
from cataloggraph.models import CrossScorer,canonical_pair
from cataloggraph.controlled import development
from cataloggraph.data import write_json

torch.set_num_threads(2)
_,_,valid,_=development();pairs=valid[:64]
scorer=CrossScorer.load('models/unseen-roberta/cross',device='cpu')
reference=scorer.predict_proba(pairs,batch_size=2)
options=ort.SessionOptions();options.intra_op_num_threads=2
report={}
for name in ['model.onnx','model-int8.onnx']:
    session=ort.InferenceSession('artifacts/onnx/accurate/'+name,sess_options=options,providers=['CPUExecutionProvider'])
    for batch_size in [2,16]:
        p=[];start=time.perf_counter()
        for i in range(0,len(pairs),batch_size):
            tokens=scorer.tokens([canonical_pair(p) for p in pairs[i:i+batch_size]])
            z=session.run(None,{k:tokens[k].numpy() for k in ['input_ids','attention_mask']})[0]
            p.extend((1/(1+np.exp(np.clip(z[:,0]-z[:,1],-80,80)))).tolist())
        p=np.array(p)
        report[name+'/'+str(batch_size)]={'max_probability_error':float(abs(p-reference).max()),'mean_probability_error':float(abs(p-reference).mean()),'seconds':time.perf_counter()-start,'probabilities':p.tolist()}
    del session
write_json('reports/onnx-audit.json',report)
print(json.dumps({k:{a:b for a,b in v.items() if a!='probabilities'} for k,v in report.items()}),flush=True)
