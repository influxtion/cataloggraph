"""Validation-selected feature/neural fusion; fixed grid, all outcomes retained."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit,logit
from sklearn.metrics import average_precision_score
from cataloggraph.controlled import development
from cataloggraph.unseen import read
from cataloggraph.metrics import classification,operating_threshold
from cataloggraph.benchmark import publish_freeze
from cataloggraph.data import write_json
_,_,_,y=development();_,test_y=read('test')
neural=np.load('artifacts/onnx/accurate-v2/probabilities.npz')
cheap=np.load('experiments/portable-valid.npy')
test_cheap=np.load('experiments/portable-cascade-v1/predictions.npz')['cheap']
def fuse(a,b,w):return expit((1-w)*logit(np.clip(a,1e-6,1-1e-6))+w*logit(np.clip(b,1e-6,1-1e-6)))
grid=[]
for weight in [0.,.1,.25,.5,.75,1.]:
    p=fuse(neural['validation'],cheap,weight)
    grid.append({'cheap_weight':weight,**classification(y,p,operating_threshold(y,p))})
selected=max(grid,key=lambda r:r['average_precision'])
publish_freeze(Path('experiments/score-fusion-v1/selection.json'),{'criterion':'validation AP','grid':grid,'selected':selected})
report={'validation':grid,'selected':selected,'test':classification(test_y,fuse(neural['test'],test_cheap,selected['cheap_weight']),selected['threshold']),
        'interpretation':'Same frozen models; validation-only logit weight and F1 threshold. Previously observed test.'}
write_json('reports/score-fusion.json',report);print(json.dumps(report),flush=True)
