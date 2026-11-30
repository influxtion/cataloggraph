"""Check frozen selection, paired budgets and aggregate repair arithmetic."""
import json,math,sys,hashlib
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parents[1]
read=lambda name:json.loads((root/'reports'/name).read_text(encoding='utf8'))
selection=read('repair-selection.json');summary=read('repair-study.json');protocol=read('repair-protocol-v2.json');checks=0
eligible=[k for k,v in selection['development'].items() if v['eligible']]
assert selection['selected']==min(eligible,key=lambda m:(selection['development'][m]['false_pairs'],-selection['development'][m]['true_pairs'],m));checks+=1
for category in ['camera','notebook']:
 report=read(f'repair-v2-evaluation-{category}.json');trials=report['trials'];assert [t['seed'] for t in trials]==protocol['evaluation']['seeds'];checks+=1
 for t in trials:
  assert t['initial_neural_calls']<=512 and t['rate']==.03
  for method,result in t['methods'].items():
   assert [p['judgements'] for p in result['curve']]==protocol['audit_judgement_budgets']
   prior=t['initial']
   for p in result['curve']:
    assert p['audited_bridges']*3==p['judgements'];assert 0<=p['false_pairs']<=prior['false_pairs'];assert 0<=p['true_pairs']<=prior['true_pairs']
    assert math.isclose(p['pair_precision'],p['true_pairs']/max(1,p['true_pairs']+p['false_pairs']),abs_tol=1e-12);prior=p
   checks+=1
 totals=summary['categories'][category]
 for method,m in totals['methods'].items():
  assert m['false_pairs']==sum(t['methods'][method]['curve'][-1]['false_pairs'] for t in trials)
  assert m['true_pairs']==sum(t['methods'][method]['curve'][-1]['true_pairs'] for t in trials)
  assert math.isclose(m['true_retention'],m['true_pairs']/totals['initial_true_pairs'],abs_tol=1e-12);checks+=1
 assert totals['passes']==(totals['methods'][selection['selected']]['true_retention']>=.95 and all(totals['comparisons'][b]['paired_seed_bootstrap_95'][0]>0 for b in ['random','score']))
assert summary['promote']==all(c['passes'] for c in summary['categories'].values());checks+=1
print(json.dumps({'passed':checks,'selected':selection['selected'],'promoted':summary['promote']}))

if '--raw' in sys.argv:
 for category in ['camera','notebook']:
  labels=json.loads((root/f'experiments/repair-v1/{category}-labels.json').read_text(encoding='utf8'))
  def metrics(decisions):
   parent={k:k for k in labels}
   def find(k):
    while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
    return k
   for d in decisions:
    if d['action']=='match':parent[find(d['a'])]=find(d['b'])
   for d in decisions:
    if d['action']=='different':assert find(d['a'])!=find(d['b'])
   counts={}
   for k,gold in labels.items():counts.setdefault(find(k),Counter())[gold]+=1
   tp=sum(n*(n-1)//2 for c in counts.values() for n in c.values());all_pairs=sum(sum(c.values())*(sum(c.values())-1)//2 for c in counts.values())
   return tp,all_pairs-tp
  for phase in ['evaluation','sensitivity']:
   report=read(f'repair-v2-{phase}-{category}.json')
   for t in report['trials']:
    name=f"{category}-{t['rate']}-{t['seed']}";folder=root/f'experiments/repair-v1/{phase}'
    initial=json.loads((folder/(name+'.json')).read_text(encoding='utf8'))
    assert metrics(initial['decisions'])==(t['initial']['true_pairs'],t['initial']['false_pairs']);checks+=1
    for method,result in t['methods'].items():
     decisions=[dict(d) for d in initial['decisions']];by_key={d['key']:d for d in decisions};checked=set()
     trace=json.loads((folder/(name+'-'+method+'-trace.json')).read_text(encoding='utf8'))
     for i,d in enumerate(trace,1):
      assert d['key'] not in checked;checked.add(d['key']);edge=by_key[d['key']];assert edge['action']=='match'
      truth=labels[edge['a']]==labels[edge['b']];assert truth==d['truth']
      votes=[]
      for v in range(3):
       payload=json.dumps(['audit',category,t['seed'],d['key'],v],ensure_ascii=False,separators=(',',':')).encode('utf8')
       flip=int.from_bytes(hashlib.sha256(payload).digest()[:4],'little')/4294967296<t['rate'];votes.append(truth!=flip)
      assert votes==d['votes'] and d['split']==(sum(votes)<2)
      if d['split']:edge['action']='different'
      for point in result['curve']:
       if point['judgements']==i*3:assert metrics(decisions)==(point['true_pairs'],point['false_pairs']);checks+=1
 print(json.dumps({'raw_passed_total':checks,'scope':'All primary and sensitivity traces, deterministic votes, constraints, and exact true/false group-pair counts'}))
