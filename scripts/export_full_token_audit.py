import json
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer
from cataloggraph.models import canonical_pair,text
data=json.loads(Path('web/dist/audit-local-data.json').read_text(encoding='utf8'))
tokenizer=AutoTokenizer.from_pretrained('models/unseen-roberta/cross')
output={}
for split,pairs in data.items():
    output[split]=[tokenizer(text(a),text(b),max_length=160,truncation=True)['input_ids'] for a,b in map(canonical_pair,pairs)]
Path('experiments/browser-wasm-v2/python-tokens.json').write_text(json.dumps(output))
Path('experiments/browser-wasm-v2/native-gate.json').write_text(json.dumps({
    'validation':np.load('experiments/portable-valid.npy').tolist(),
    'test':np.load('experiments/portable-cascade-v1/predictions.npz')['cheap'].tolist()}))
print({s:len(rows) for s,rows in output.items()})
