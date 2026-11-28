import json
import numpy as np
from transformers import AutoTokenizer
from cataloggraph.models import canonical_pair,text
from cataloggraph.data import write_json
rows=json.load(open('web/test/gate-fixtures.json',encoding='utf8'))
tokenizer=AutoTokenizer.from_pretrained('models/unseen-roberta/cross')
prob=np.load('artifacts/onnx/accurate-v2/probabilities.npz')['validation']
for i,r in enumerate(rows):
    a,b=canonical_pair(r['pair'])
    r['token_ids']=tokenizer(text(a),text(b),max_length=160,truncation=True)['input_ids']
    r['neural_probability']=float(prob[i])
write_json('web/test/gate-fixtures.json',rows)
write_json('web/dist/parity-fixtures.json',[{'pair':r['pair'],'expected':r['neural_probability']} for r in rows[:8]])
