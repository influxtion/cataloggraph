"""Export fixed native predictions for replay through the browser's queue code."""
import json
from pathlib import Path
import numpy as np
from cataloggraph.data import write_json
root=Path('experiments/transfer-catalogs')
for category in ['camera','notebook']:
    p=np.load(root/f'{category}-scores.npy')
    if np.isnan(p).any():raise ValueError('Scoring unfinished')
    write_json(root/f'{category}-native-scores.json',p.tolist())
