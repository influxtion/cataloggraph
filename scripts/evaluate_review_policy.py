"""Controlled, exploratory human-review policy ablation on frozen scores.

No model refitting. This follows the observed transfer experiment, so its
results are exploratory rather than an independent generalization test.
"""
import json,time
from collections import Counter
from math import comb
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from cataloggraph.portable import features
from cataloggraph.data import write_json
from cataloggraph.benchmark import publish_freeze

root=Path('experiments/transfer-catalogs')
protocol={'status':'Exploratory follow-up on observed categories; all policies below fixed before this run.',
    'candidates':'Original browser BM25 k12 pool, unchanged.', 'models':['cheap','cascade'],
    'policies':['score','score_with_constraints','coverage_with_constraints'],
    'coverage':'Rank by floor(min(score,.999999)*20), then component-size product, then score, BM25, stable edge key. Width .05 is fixed, not tuned.',
    'constraints':'Confirmed different-product decisions block all questions between the corresponding confirmed components.',
    'budgets':[64,128,256,512], 'reviewer':'Perfect oracle; confirmed merges only. No automatic model merges.',
    'primary_outcome':'Fraction of all gold same-product pairs connected after 512 reviews; also report correct-review count.'}
publish_freeze(root/'review-policy-protocol.json',protocol)
model=joblib.load('experiments/portable-gate.joblib');report={'protocol':protocol,'categories':{}}
original=json.loads(Path('reports/transfer-review.json').read_text())
for category in ['camera','notebook']:
    rows=json.loads((root/f'{category}.json').read_text(encoding='utf8'));by_id={r['id']:i for i,r in enumerate(rows)}
    edges=json.loads((root/f'{category}-candidates.json').read_text())['edges']
    aa=np.array([by_id[e['a']] for e in edges]);bb=np.array([by_id[e['b']] for e in edges])
    truth=np.array([rows[a]['entity_id']==rows[b]['entity_id'] for a,b in zip(aa,bb)])
    pairs=[(rows[a],rows[b]) for a,b in zip(aa,bb)]
    with threadpool_limits(limits=2):cheap=model.predict_proba(np.array([features(p) for p in pairs],dtype=np.float32))[:,1]
    scores={'cheap':cheap,'cascade':np.load(root/f'{category}-scores.npy')}
    gold=Counter(r['entity_id'] for r in rows);total=sum(comb(n,2) for n in gold.values())
    output={}
    for ranker,probability in scores.items():
        order=sorted(range(len(edges)),key=lambda i:(-probability[i],-edges[i]['retrieval'],edges[i]['key']))
        buckets=np.minimum((probability*20).astype(int),19)
        for policy in protocol['policies']:
            parent=list(range(len(rows)));size=[1]*len(rows);reviewed=set();negative=[];correct=implied=0;curve=[];started=time.perf_counter()
            def find(a):
                while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
                return a
            for budget in range(1,513):
                blocked={tuple(sorted((find(a),find(b)))) for a,b in negative} if policy!='score' else set()
                chosen=None;best=None
                for i in order:
                    if i in reviewed:continue
                    a,b=find(int(aa[i])),find(int(bb[i]))
                    if a==b or tuple(sorted((a,b))) in blocked:continue
                    if policy!='coverage_with_constraints':chosen=i;break
                    # order is descending score; no lower bucket can win.
                    if best is not None and buckets[i]<best[0]:break
                    priority=(int(buckets[i]),size[a]*size[b],float(probability[i]),edges[i]['retrieval'])
                    if best is None or priority>best:best=priority;chosen=i
                if chosen is None:break
                reviewed.add(chosen);a,b=find(int(aa[chosen])),find(int(bb[chosen]))
                if truth[chosen]:correct+=1;implied+=size[a]*size[b];parent[b]=a;size[a]+=size[b]
                else:negative.append((a,b))
                if budget in protocol['budgets']:
                    connected=Counter(find(i) for i in range(len(rows)))
                    curve.append({'reviews':budget,'correct_reviews':correct,'precision':correct/budget,'implied_positive_pairs':implied,'all_pair_recall':implied/total,
                        'nontrivial_groups':sum(n>1 for n in connected.values()),'largest_group':max(connected.values())})
            output[ranker+'__'+policy]={'curve':curve,'simulation_seconds':time.perf_counter()-started}
            if policy=='score':
                expected=original['categories'][category]['rankers'][ranker]['review_curve']
                assert [(x['correct_reviews'],x['implied_positive_pairs']) for x in curve]==[(x['useful_merges'],x['implied_correct_pairs']) for x in expected]
            print(category,ranker,policy,json.dumps(curve[-1]),flush=True)
    report['categories'][category]=output;write_json('reports/review-policy-ablation.json',report)
