"""Frozen WDC-to-ALASKA transfer and oracle-assisted review workload simulation.

No target-category tuning or training. All four prespecified rankers reported.
Oracle labels simulate perfect human decisions, not automatic model accuracy.
"""
import argparse,json,time
from pathlib import Path
from collections import Counter
from math import comb
import numpy as np
import onnxruntime as ort
from transformers import AutoTokenizer
from sklearn.metrics import average_precision_score
import joblib
from threadpoolctl import threadpool_limits
from cataloggraph.portable import features
from cataloggraph.models import canonical_pair,text
from cataloggraph.graph_lexical import model_codes,code_evidence
from cataloggraph.data import write_json,sha256
from cataloggraph.benchmark import publish_freeze

root=Path('experiments/transfer-catalogs')
parser=argparse.ArgumentParser();parser.add_argument('--bridges',action='store_true');args=parser.parse_args()
suffix='-bridges' if args.bridges else ''
manifest=json.loads(Path('web/dist/models/accurate-v2/manifest.json').read_text())
gate_config=json.loads(Path('web/dist/gate.json').read_text())
protocol={'categories':['camera','notebook'],'rankers':['bm25','model_code','cheap','cascade'],
    'budgets':[64,128,256,512],'k':12,'model_sha256':manifest['sha256'],'gate_threshold':gate_config['threshold'],
    'selection':'All WDC-frozen settings; no target-label tuning','candidate_source':'Unmodified browser candidates() implementation',
    'simulation':'Perfect reviewer labels; skip pairs already joined by confirmed matches. Rank by method score then BM25 then edge key.'}
if args.bridges:
    protocol.update(selection='Exploratory blocking follow-up after original target results; WDC model and gate unchanged.',candidate_source='Original k12 candidates plus three stable source-diverse code anchors; max posting 512.')
publish_freeze(root/f'protocol{suffix}.json',protocol)
tokenizer=AutoTokenizer.from_pretrained('models/unseen-roberta/cross')
options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
session=ort.InferenceSession('artifacts/onnx/accurate-v2/model-int8-channel.onnx',sess_options=options,providers=['CPUExecutionProvider'])
gate=joblib.load('experiments/portable-gate.joblib')
report={'protocol':protocol,'categories':{}}
for category in ['camera','notebook']:
    rows=json.loads((root/f'{category}.json').read_text(encoding='utf8'));by_id={r['id']:r for r in rows}
    candidate=json.loads((root/f'{category}{suffix}-candidates.json').read_text());edges=candidate['edges']
    code=model_codes(rows);labels=np.array([int(by_id[e['a']]['entity_id']==by_id[e['b']]['entity_id']) for e in edges])
    pairs=[(by_id[e['a']],by_id[e['b']]) for e in edges]
    with threadpool_limits(limits=2):cheap=gate.predict_proba(np.array([features(p) for p in pairs],dtype=np.float32))[:,1]
    output=root/f'{category}{suffix}-scores.npy';scores=np.load(output) if output.exists() else np.full(len(edges),np.nan)
    if args.bridges and not output.exists():
        original=json.loads((root/f'{category}-candidates.json').read_text())['edges']
        assert [e['key'] for e in edges[:len(original)]]==[e['key'] for e in original]
        scores[:len(original)]=np.load(root/f'{category}-scores.npy')
    started=time.perf_counter();calls=0
    for i,pair in enumerate(pairs):
        if not np.isnan(scores[i]):continue
        if cheap[i]<gate_config['threshold']:scores[i]=0.
        else:
            a,b=canonical_pair(pair);t=tokenizer(text(a),text(b),max_length=160,truncation=True,return_tensors='np')
            z=session.run(None,{k:t[k].astype(np.int64) for k in ['input_ids','attention_mask']})[0]
            scores[i]=1/(1+np.exp(np.clip(z[0,0]-z[0,1],-80,80)));calls+=1
        if (i+1)%500==0:np.save(output,scores);print(category,i+1,len(edges),calls,flush=True)
    np.save(output,scores)
    rankers={'bm25':[e['retrieval'] for e in edges],'model_code':[code_evidence(code,(e['a'],e['b']))[0] for e in edges], 'cheap':cheap,'cascade':scores}
    counts=Counter(r['entity_id'] for r in rows);gold_pairs=sum(comb(n,2) for n in counts.values())
    result={'records':len(rows),'entities':len(counts),'candidate_pairs':len(edges),'positive_candidate_pairs':int(sum(labels)),
        'all_positive_pairs':gold_pairs,'direct_candidate_recall':float(sum(labels)/gold_pairs),
        'candidate_milliseconds':candidate['milliseconds'],'native_scoring_seconds_this_run':time.perf_counter()-started,
        'neural_calls_total':int(sum(cheap>=gate_config['threshold'])),'rankers':{}}
    for name,values in rankers.items():
        order=sorted(range(len(edges)),key=lambda i:(-values[i],-edges[i]['retrieval'],edges[i]['key']))
        parent={r['id']:r['id'] for r in rows};size={r['id']:1 for r in rows}
        def find(a):
            while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
            return a
        reviewed=positive=implied=skipped=0;history=[]
        for i in order:
            a,b=find(edges[i]['a']),find(edges[i]['b'])
            if a==b:skipped+=1;continue
            reviewed+=1
            if labels[i]:
                positive+=1;implied+=size[a]*size[b];parent[b]=a;size[a]+=size[b]
            if reviewed in [64,128,256,512]:history.append({'reviews':reviewed,'useful_merges':positive,'positive_review_fraction':positive/reviewed,'implied_correct_pairs':implied,'all_pair_recall':implied/gold_pairs,'redundant_questions_skipped':skipped})
            if reviewed==512:break
        result['rankers'][name]={'candidate_average_precision':float(average_precision_score(labels,values)),'review_curve':history}
    report['categories'][category]=result
    write_json(f'reports/transfer-review{suffix}.json',report);print(category,json.dumps(result['rankers']),flush=True)
