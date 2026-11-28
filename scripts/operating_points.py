"""Predeclared validation precision targets; report every target on test."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_curve
from cataloggraph.controlled import development
from cataloggraph.unseen import read
from cataloggraph.metrics import classification
from cataloggraph.data import write_json

_,_,_,valid_y=development();_,test_y=read('test')
scores=np.load('artifacts/onnx/accurate-v2/probabilities.npz')
precision,recall,thresholds=precision_recall_curve(valid_y,scores['validation'])
points=[]
for target in [.85,.90,.95,.98]:
    eligible=np.flatnonzero((precision[:-1]>=target)&(recall[:-1]>=.05))
    if not len(eligible):
        points.append({'target_precision':target,'status':'no validation threshold with recall >= 5%'});continue
    index=eligible[np.argmax(recall[eligible])];threshold=float(thresholds[index])
    points.append({'target_precision':target,'threshold':threshold,
        'validation':classification(valid_y,scores['validation'],threshold),
        'test':classification(test_y,scores['test'],threshold)})
report={'selection':'Maximum validation recall at each fixed precision target, minimum validation recall 5%; all targets reported',
        'runtime':'Native ONNX int8, single-pair execution','points':points}
write_json('reports/precision-operating-points.json',report)
print(json.dumps(report),flush=True)
