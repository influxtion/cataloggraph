"""Treat the deployed fast ranker as a standalone matching baseline too."""
from pathlib import Path
import json
import numpy as np
from cataloggraph.controlled import development
from cataloggraph.unseen import read
from cataloggraph.metrics import classification,operating_threshold
from cataloggraph.data import write_json,sha256
from cataloggraph.benchmark import publish_freeze
_,_,_,validation_labels=development();validation=np.load('experiments/portable-valid.npy')
threshold=operating_threshold(validation_labels,validation)
policy={'threshold':threshold,'selection':'Maximum F1 on the same identity-disjoint validation; no test threshold tuning',
        'timing':'Added as a stronger standalone baseline after the other pipelines had been evaluated on this benchmark.',
        'gate_json_sha256':sha256('web/dist/gate.json')}
publish_freeze(Path('experiments/portable-classifier-v1/selection.json'),policy)
_,labels=read('test');scores=np.load('experiments/portable-cascade-v1/predictions.npz')['cheap']
report={**policy,'validation':classification(validation_labels,validation,threshold),'test':classification(labels,scores,threshold),'model':'Portable 220-tree classifier, no neural model'}
write_json('reports/portable-classifier.json',report);print(json.dumps(report))
