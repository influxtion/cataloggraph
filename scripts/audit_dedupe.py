"""Audit the matched-data comparator; --raw requires released evidence archives."""
import hashlib,json,math,sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
report=json.loads((root/'reports/dedupe-comparison.json').read_text(encoding='utf8'))
selection=report['selection'];checks=0
assert selection['selected']==max(selection['configurations'],key=lambda n:selection['configurations'][n]['validation']['average_precision']);checks+=1
for name,m in report['test'].items():
 assert m['n']==4500 and m['positives']==500
 assert m['tp']+m['fn']==500 and m['tn']+m['fp']==4000
 assert math.isclose(m['f1'],2*m['tp']/(2*m['tp']+m['fp']+m['fn']),abs_tol=1e-12)
 assert m['threshold']==selection['configurations'][name]['validation']['threshold'];checks+=1
c=report['browser_comparison'];assert math.isclose(c['delta'],c['browser_f1']-c['dedupe_f1'],abs_tol=1e-12);checks+=1
if '--raw' in sys.argv:
 import numpy as np
 from cataloggraph.metrics import classification,operating_threshold
 folder=root/'experiments/dedupe-v1';labels=np.load(folder/'labels.npz')
 assert hashlib.sha256((folder/'selection.json').read_bytes()).hexdigest()==report['selection_sha256'];checks+=1
 for name,config in selection['configurations'].items():
  assert hashlib.sha256((folder/(name+'.settings')).read_bytes()).hexdigest()==config['settings_sha256'];checks+=1
  for split in ['valid','test']:
   p=np.load(folder/(name+'-'+split+'.npy'));assert np.isfinite(p).all() and (p>=0).all() and (p<=1).all()
   target=config['validation'] if split=='valid' else report['test'][name];actual=classification(labels[split],p,target['threshold'])
   for key in actual:assert math.isclose(actual[key],target[key],rel_tol=1e-10,abs_tol=1e-10)
   if split=='valid':assert operating_threshold(labels[split],p)==target['threshold']
   checks+=1
print(json.dumps({'passed':checks,'raw':'--raw' in sys.argv,'selected':selection['selected']}))
