"""Verify headline reports from confusion counts, replay totals, and raw scores."""
import argparse
import hashlib
import json
import math
from pathlib import Path

parser=argparse.ArgumentParser();parser.add_argument('--raw',action='store_true');args=parser.parse_args()
root=Path(__file__).resolve().parents[1];checks=[];inputs={}
def read(name):
    p=root/name;inputs[name]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
    return json.loads(p.read_text(encoding='utf-8'))
def close(a,b,label):
    if not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-9):raise AssertionError(f'{label}: {a} != {b}')
def walk(value,path):
    if isinstance(value,dict):
        if {'tp','fp','fn','tn','f1'}<=value.keys():
            tp,fp,fn,tn=(value[k] for k in ['tp','fp','fn','tn'])
            assert all(isinstance(x,int) and x>=0 for x in [tp,fp,fn,tn]),path
            close(value['f1'],2*tp/max(1,2*tp+fp+fn),path+' F1')
            close(value['precision'],tp/max(1,tp+fp),path+' precision');close(value['recall'],tp/max(1,tp+fn),path+' recall')
            if 'n' in value:assert value['n']==tp+fp+fn+tn,path
            if 'positives' in value:assert value['positives']==tp+fn,path
            checks.append(path)
        for key,v in value.items():walk(v,path+'/'+key)
    elif isinstance(value,list):
        for i,v in enumerate(value):walk(v,path+f'/{i}')
names=['browser-wasm-v2','portable-classifier','unseen-test','progressive-review','impact-refinement','quick-ranking-optimization']
if (root/'reports/controlled-neural.json').exists():names.append('controlled-neural')
reports={name:read('reports/'+name+'.json') for name in names}
if (root/'reports/balanced-review.json').exists():reports['balanced-review']=read('reports/balanced-review.json')
for name,value in reports.items():walk(value,name)
browser=reports['browser-wasm-v2'];close(browser['calls_saved_fraction'],1-browser['neural_calls']/browser['full']['n'],'saved calls')
close(browser['paired_browser_vs_portable_f1']['delta'],browser['gated']['f1']-reports['portable-classifier']['test']['f1'],'browser baseline delta')
for category,variants in reports['progressive-review']['categories'].items():
    policies={**variants,'targeted':reports['impact-refinement']['categories'][category]}
    if 'balanced-review' in reports:policies['balanced']=reports['balanced-review']['categories'][category]
    for name,result in policies.items():
        last=result['curve'][-1];audit=result['coverage_audit'];assert sum(audit['per_entity_pairs'].values())==last['implied_positive_pairs']
        close(audit['top_entity_pair_share'],max(audit['per_entity_pairs'].values())/last['implied_positive_pairs'],category+'/'+name+' concentration')
        for point in result['curve']:
            assert 0<=point['correct_reviews']<=point['reviews']
            if name.startswith('progressive') or name in ['targeted','balanced']:assert point['neural_calls']<=512
            if name.startswith('cheap'):assert point['neural_calls']==0
        checks.append(category+'/'+name+' replay totals')
for result in reports['quick-ranking-optimization']['results']:
    assert all(r['max_score_error']==0 for r in result['runs'])
    close(result['speedup'],result['baseline_median_milliseconds']/result['cached_median_milliseconds'],'quick ranking speedup')
if args.raw:
    import numpy as np
    from cataloggraph.unseen import read as pairs
    from cataloggraph.metrics import classification
    _,labels=pairs('test')
    raw=read('experiments/browser-wasm-v2/test.json');p=np.array([r['probability'] for r in raw])
    assert {r['model'] for r in raw}=={browser['model_sha256']}
    cheap=np.load(root/'experiments/portable-cascade-v1/predictions.npz')['cheap']
    kept=cheap>=browser['gate_threshold'];assert int(sum(kept))==browser['neural_calls']
    def verify(expected,probabilities,name):
        actual=classification(labels,probabilities,expected['threshold'])
        for key in ['tp','fp','fn','tn','f1','average_precision']:close(actual[key],expected[key],name+'/'+key)
        checks.append(name+' raw-score recomputation')
    verify(browser['full'],p,'browser full');verify(browser['gated'],np.where(kept,p,0),'browser gated')
    verify(reports['portable-classifier']['test'],cheap,'portable classifier')
    if 'controlled-neural' in reports:
        controlled=reports['controlled-neural'];selection=read('experiments/controlled-evaluation/selection.json')
        for name,metrics in controlled['trials'].items():verify(metrics,np.load(root/f'experiments/controlled-evaluation/{name}.npy'),name)
        for name,keys in selection['ensemble_definitions'].items():verify(controlled['ensembles'][name],np.mean([np.load(root/f'experiments/controlled-evaluation/{k}.npy') for k in keys],axis=0),name+' ensemble')
    checks.append('Raw predictions match published headline metrics')
output={'passed':len(checks),'raw_scores_checked':args.raw,'checks':checks,'input_sha256':inputs}
if args.raw:(root/'reports/evidence-audit.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps({'passed':len(checks),'raw_scores_checked':args.raw}))
