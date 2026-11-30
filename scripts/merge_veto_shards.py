"""Merge complete, disjoint evaluation shards without changing trial outcomes."""
import argparse,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=json.loads((ROOT/'reports/repair-veto-protocol.json').read_text())
parser=argparse.ArgumentParser();parser.add_argument('--category',choices=['camera','notebook','monitor']);args=parser.parse_args()
for category,shards in [('camera',4),('notebook',2),('monitor',2)]:
 if args.category and args.category!=category:continue
 trials=[]
 for shard in range(shards):
  r=json.loads((ROOT/f'reports/repair-veto-evaluation-{category}-shard-{shard}.json').read_text())
  assert r['protocol']==p and r['phase']=='evaluation' and r['category']==category
  expected={(m,s) for m in p['noise'] for i,s in enumerate(p['evaluation']['seeds']) if i%shards==shard}
  assert {(t['mode'],t['seed']) for t in r['trials']}==expected
  assert len(r['trials'])==len(expected)
  trials.extend(r['trials'])
 assert len(trials)==len(p['noise'])*len(p['evaluation']['seeds'])
 trials.sort(key=lambda t:(list(p['noise']).index(t['mode']),p['evaluation']['seeds'].index(t['seed'])))
 (ROOT/f'reports/repair-veto-evaluation-{category}.json').write_text(json.dumps(dict(protocol=p,phase='evaluation',category=category,trials=trials),indent=2)+'\n')
 print(category,len(trials),'complete trials')
