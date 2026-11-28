"""Evaluate every frozen seed together, including unfavorable outcomes."""
import gc
import json
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer
from cataloggraph.controlled import Matcher,predict,strings,CONFIG,development
from cataloggraph.models import ROBERTA,hf_args
from cataloggraph.unseen import read
from cataloggraph.metrics import classification,operating_threshold
from cataloggraph.data import write_json
from cataloggraph.benchmark import publish_freeze
from cataloggraph.checkpoint import restore

root=Path('experiments/controlled-evaluation');root.mkdir(parents=True,exist_ok=True)
trials=[(arm,seed,Path('experiments/identifier-v1' if arm=='identifier' else 'experiments/controlled-v1')/f'{arm}-{seed}') for arm in ['roberta','ditto','identifier'] for seed in CONFIG['seeds']]
for _,_,path in trials:
    if not (path/'complete.json').exists():raise RuntimeError('Training not finished: '+str(path))
selection={f'{a}-{s}':json.loads((p/'selection.json').read_text()) for a,s,p in trials}
chosen=max(selection,key=lambda k:selection[k]['average_precision'])
_,_,valid,v=development()
ensemble_definitions={arm:[f'{arm}-{seed}' for seed in CONFIG['seeds']] for arm in ['roberta','ditto','identifier']}
ensemble_definitions['all_nine']=list(selection)
validation_predictions={f'{a}-{s}':np.load(p/'valid.npy') for a,s,p in trials}
ensemble_validation={}
for name,keys in ensemble_definitions.items():
    p=np.mean([validation_predictions[k] for k in keys],axis=0)
    ensemble_validation[name]=classification(v,p,operating_threshold(v,p))
selected_ensemble=max(ensemble_validation,key=lambda k:ensemble_validation[k]['average_precision'])
publish_freeze(root/'selection.json',dict(trials=selection,selected_single_checkpoint=chosen,criterion='highest validation AP across the nine predeclared runs',
    ensemble_definitions=ensemble_definitions,ensemble_validation=ensemble_validation,selected_ensemble=selected_ensemble))
items,y=read('test')
tokenizer=AutoTokenizer.from_pretrained(ROBERTA,**hf_args(ROBERTA))
device='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(4)
report={'selection':chosen,'trials':{},'methods':{},'protocol':'Matched backbone, optimizer, serialization fields, seed, training pairs, six epochs and validation selection. Ditto arm adds deletion MixDA; identifier arm adds deterministic title evidence. Previously observed test, not a blind new benchmark.'}
report['ensemble_selection']=selected_ensemble;report['ensembles']={}
for arm,seed,folder in trials:
    key=f'{arm}-{seed}';out=root/(key+'.npy')
    if out.exists():p=np.load(out)
    else:
        model=Matcher().to(device)
        checkpoint=restore(folder)
        model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True))
        p=predict(model,tokenizer,strings(items,arm),device)
        np.save(out,p)
        del model;gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
        if (folder/'remote.json').exists():checkpoint.unlink()
    metrics=classification(y,p,selection[key]['threshold'])
    report['trials'][key]=dict(**metrics,validation=selection[key],training=json.loads((folder/'complete.json').read_text()))
    print(key,json.dumps(metrics),flush=True)
for name,keys in ensemble_definitions.items():
    p=np.mean([np.load(root/(k+'.npy')) for k in keys],axis=0)
    report['ensembles'][name]=dict(**classification(y,p,ensemble_validation[name]['threshold']),model_count=len(keys),validation=ensemble_validation[name],
        note='Arithmetic probability mean; incurs one forward pass per member, not the single-model browser runtime.')
for arm in ['roberta','ditto','identifier']:
    f=[report['trials'][f'{arm}-{seed}']['f1'] for seed in CONFIG['seeds']]
    report['methods'][arm]={'mean_f1':float(np.mean(f)),'sd_f1':float(np.std(f,ddof=1)),'seeds':CONFIG['seeds']}
# Paired bootstrap over left-hand product identities for the fixed primary seed.
entity_groups={}
for i,(a,b) in enumerate(items):entity_groups.setdefault(a['entity_id'],[]).append(i)
groups=list(entity_groups.values());rng=np.random.default_rng(2026)
for baseline in ['roberta','ditto']:
    a=np.load(root/'identifier-17.npy')>=selection['identifier-17']['threshold']
    b=np.load(root/(baseline+'-17.npy'))>=selection[baseline+'-17']['threshold']
    def f1(pred,idx):
        tp=np.sum(pred[idx]&(y[idx]==1));fp=np.sum(pred[idx]&(y[idx]==0));fn=np.sum(~pred[idx]&(y[idx]==1));return 2*tp/max(1,2*tp+fp+fn)
    diffs=[]
    for _ in range(2000):
        idx=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))]);diffs.append(f1(a,idx)-f1(b,idx))
    report['identifier_vs_'+baseline]={'seed':17,'f1_delta':report['trials']['identifier-17']['f1']-report['trials'][baseline+'-17']['f1'],'paired_95_interval':np.quantile(diffs,[.025,.975]).tolist(),'groups':len(groups),'caveat':'Left-entity grouping; shared right entities can retain dependence.'}
write_json('reports/controlled-neural.json',report)
print(json.dumps(report['methods']),flush=True)
