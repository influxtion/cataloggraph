"""Verify headline reports from confusion counts, replay totals, and raw scores."""
import argparse
import hashlib
import json
import math
import statistics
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
if (root/'reports/runtime-ablation.json').exists():names.append('runtime-ablation')
reports={name:read('reports/'+name+'.json') for name in names}
if (root/'reports/balanced-review.json').exists():reports['balanced-review']=read('reports/balanced-review.json')
if (root/'reports/expanded-adaptive.json').exists():reports['expanded-adaptive']=read('reports/expanded-adaptive.json')
for name,value in reports.items():walk(value,name)
browser=reports['browser-wasm-v2'];close(browser['calls_saved_fraction'],1-browser['neural_calls']/browser['full']['n'],'saved calls')
close(browser['paired_browser_vs_portable_f1']['delta'],browser['gated']['f1']-reports['portable-classifier']['test']['f1'],'browser baseline delta')
for category,variants in reports['progressive-review']['categories'].items():
    policies={**variants,'targeted':reports['impact-refinement']['categories'][category]}
    if 'balanced-review' in reports:policies['balanced']=reports['balanced-review']['categories'][category]
    if 'expanded-adaptive' in reports:policies.update({'expanded-'+k:v for k,v in reports['expanded-adaptive']['categories'][category].items()})
    for name,result in policies.items():
        last=result['curve'][-1];audit=result['coverage_audit'];assert sum(audit['per_entity_pairs'].values())==last['implied_positive_pairs']
        close(audit['top_entity_pair_share'],max(audit['per_entity_pairs'].values())/last['implied_positive_pairs'],category+'/'+name+' concentration')
        for point in result['curve']:
            assert 0<=point['correct_reviews']<=point['reviews']
            if 'progressive' in name or name.endswith(('targeted','balanced')):assert point['neural_calls']<=512
            if 'cheap' in name:assert point['neural_calls']==0
        checks.append(category+'/'+name+' replay totals')
for result in reports['quick-ranking-optimization']['results']:
    assert all(r['max_score_error']==0 for r in result['runs'])
    close(result['speedup'],result['baseline_median_milliseconds']/result['cached_median_milliseconds'],'quick ranking speedup')
if 'controlled-neural' in reports:
    c=reports['controlled-neural']
    assert c['selection']==max(c['trials'],key=lambda k:c['trials'][k]['validation']['average_precision'])
    assert c['ensemble_selection']==max(c['ensembles'],key=lambda k:c['ensembles'][k]['validation']['average_precision'])
    for arm,m in c['methods'].items():
        values=[c['trials'][f'{arm}-{seed}']['f1'] for seed in m['seeds']]
        close(m['mean_f1'],statistics.mean(values),arm+' mean');close(m['sd_f1'],statistics.stdev(values),arm+' sample SD')
    checks.append('Validation selection and three-seed aggregates')
if 'runtime-ablation' in reports:
    r=reports['runtime-ablation'];m=r['median_seconds']
    for name,value in m.items():close(value,statistics.median(x[name]['seconds'] for x in r['runs']),name+' median')
    for key,a,b in [('combined_speedup','pytorch_fp32','onnx_int8_gate'),('quantization_speedup_same_backend','onnx_fp32','onnx_int8'),('gate_speedup_same_model','onnx_int8','onnx_int8_gate')]:close(r[key],m[a]/m[b],key)
    checks.append('Four-arm runtime medians and separate speedup factors')
if args.raw:
    import numpy as np
    from cataloggraph.metrics import classification
    def array(name,key=None):
        p=root/name;inputs[name]=hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
        loaded=np.load(p)
        if key is None:return loaded
        with loaded:return loaded[key].copy()
    labels=array('data/cache/predictions/unseen.npz','labels')
    raw=read('experiments/browser-wasm-v2/test.json');p=np.array([r['probability'] for r in raw])
    assert {r['model'] for r in raw}=={browser['model_sha256']}
    cheap=array('experiments/portable-cascade-v1/predictions.npz','cheap')
    assert np.array_equal(labels,array('experiments/portable-cascade-v1/predictions.npz','labels'))
    kept=cheap>=browser['gate_threshold'];assert int(sum(kept))==browser['neural_calls']
    def verify(expected,probabilities,name):
        actual=classification(labels,probabilities,expected['threshold'])
        for key in ['tp','fp','fn','tn','f1','average_precision']:close(actual[key],expected[key],name+'/'+key)
        checks.append(name+' raw-score recomputation')
    verify(browser['full'],p,'browser full');verify(browser['gated'],np.where(kept,p,0),'browser gated')
    verify(reports['portable-classifier']['test'],cheap,'portable classifier')
    if 'controlled-neural' in reports:
        controlled=reports['controlled-neural'];selection=read('experiments/controlled-evaluation/selection.json')
        for name,metrics in controlled['trials'].items():verify(metrics,array(f'experiments/controlled-evaluation/{name}.npy'),name)
        for name,keys in selection['ensemble_definitions'].items():verify(controlled['ensembles'][name],np.mean([array(f'experiments/controlled-evaluation/{k}.npy') for k in keys],axis=0),name+' ensemble')
    checks.append('Raw predictions match published headline metrics')
output={'passed':len(checks),'raw_scores_checked':args.raw,'checks':checks,'input_sha256':inputs}
if args.raw:(root/'reports/evidence-audit.json').write_text(json.dumps(output,indent=2)+'\n')
print(json.dumps({'passed':len(checks),'raw_scores_checked':args.raw}))
