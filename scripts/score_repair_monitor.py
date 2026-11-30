"""Cache actual frozen INT8 inference; replay reveals only budgeted predictions."""
import json,time
from pathlib import Path
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from cataloggraph.models import canonical_pair,text

root=Path('experiments/transfer-catalogs')
rows={r['id']:r for r in json.loads((root/'monitor.json').read_text())}
edges=json.loads((root/'monitor-candidates.json').read_text())['edges']
target=root/'monitor-native-scores.json'
scores=json.loads(target.read_text()) if target.exists() else [None]*len(edges)
tokenizer=AutoTokenizer.from_pretrained('models/unseen-roberta/cross')
options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
session=ort.InferenceSession('artifacts/onnx/accurate-v2/model-int8-channel.onnx',sess_options=options,providers=['CPUExecutionProvider'])
started=time.perf_counter()
for start in range(0,len(edges),8):
    indices=[i for i in range(start,min(start+8,len(edges))) if scores[i] is None]
    if not indices:continue
    pairs=[canonical_pair((rows[edges[i]['a']],rows[edges[i]['b']])) for i in indices]
    batch=tokenizer([text(p[0]) for p in pairs],[text(p[1]) for p in pairs],max_length=160,truncation=True,padding=True,return_tensors='np')
    z=session.run(None,{k:batch[k].astype(np.int64) for k in ['input_ids','attention_mask']})[0]
    values=1/(1+np.exp(np.clip(z[:,0]-z[:,1],-80,80)))
    for i,value in zip(indices,values):scores[i]=float(value)
    if start%512==0:
        target.write_text(json.dumps(scores));print(start,len(edges),round(time.perf_counter()-started,1),flush=True)
target.write_text(json.dumps(scores));print('Completed',len(edges),'native INT8 scores',flush=True)
