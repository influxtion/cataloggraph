"""Select stopping rules on development data; evaluate only frozen fresh trials."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads((ROOT/p).read_text(encoding='utf8'))
parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['select','evaluation']);args=parser.parse_args()
p=read('reports/repair-veto-protocol.json');phase='development' if args.phase=='select' else 'evaluation'
trials=[];inputs={}
for c in p[phase]['categories']:
 name=f'reports/repair-veto-{phase}-{c}.json';r=read(name)
 assert r['protocol']==p and len(r['trials'])==len(p[phase]['seeds'])*len(p['noise'])
 trials.extend(r['trials']);inputs[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
cells={f'{c}/{m}':[t for t in trials if t['category']==c and t['mode']==m] for c in p[phase]['categories'] for m in p['noise']}
methods=sorted(trials[0]['methods'])
def aggregate(method,rows):
 tp=sum(t['methods'][method]['true_pairs'] for t in rows);fp=sum(t['methods'][method]['false_pairs'] for t in rows)
 itp=sum(t['initial']['true_pairs'] for t in rows);ifp=sum(t['initial']['false_pairs'] for t in rows)
 return dict(true_pairs=tp,false_pairs=fp,initial_true_pairs=itp,initial_false_pairs=ifp,true_retention=tp/max(1,itp),false_fraction=fp/max(1,ifp),worst_seed_retention=min(t['methods'][method]['true_pairs']/max(1,t['initial']['true_pairs']) for t in rows),judgments=sum(t['methods'][method]['judgments'] for t in rows))
summaries={m:dict(cells={k:aggregate(m,v) for k,v in cells.items()},pooled=aggregate(m,trials)) for m in methods}
for m,s in summaries.items():
 s['eligible']=s['pooled']['worst_seed_retention']>=.99
 s['selection_score']=float(np.mean([v['false_fraction'] for v in s['cells'].values()]))
key=lambda m:(summaries[m]['selection_score'],summaries[m]['pooled']['false_pairs'],-summaries[m]['pooled']['true_pairs'],m)
baseline_methods=[m for m in methods if m.split('/')[1] not in p['candidate_rules']]
if args.phase=='select':
 baseline=min([m for m in baseline_methods if summaries[m]['eligible']],key=key)
 eligible=[m for m in methods if m not in baseline_methods and summaries[m]['eligible']]
 candidate=min(eligible,key=key) if eligible else None
 result=dict(protocol_sha256=hashlib.sha256((ROOT/'reports/repair-veto-protocol.json').read_bytes()).hexdigest(),baseline=baseline,candidate=candidate,strongest_unconstrained_baseline=min(baseline_methods,key=key),proceed_to_evaluation=candidate is not None and key(candidate)[0]<key(baseline)[0],input_sha256=inputs,development=summaries)
 target=ROOT/'reports/repair-veto-selection.json'
 if target.exists():raise FileExistsError('Selection is immutable')
 target.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
 print(json.dumps({k:v for k,v in result.items() if k not in ['development','input_sha256']},indent=2));raise SystemExit
selection=read('reports/repair-veto-selection.json');assert selection['proceed_to_evaluation']
assert selection['protocol_sha256']==hashlib.sha256((ROOT/'reports/repair-veto-protocol.json').read_bytes()).hexdigest()
baseline=selection['baseline'];candidate=selection['candidate']
def compare(rows,other=baseline):
 rng=np.random.default_rng(20261130);groups=[[t for t in rows if t['category']==c] for c in sorted({t['category'] for t in rows})]
 deltas=[np.array([t['methods'][other]['false_pairs']-t['methods'][candidate]['false_pairs'] for t in g]) for g in groups]
 boot=sum(d[rng.integers(0,len(d),size=(10000,len(d)))].sum(axis=1) for d in deltas);d=np.concatenate(deltas)
 null=(rng.choice([-1,1],size=(10000,len(d)))*d).sum(axis=1)
 a=aggregate(candidate,rows);b=aggregate(other,rows)
 return dict(baseline=other,candidate=candidate,baseline_false_pairs=b['false_pairs'],candidate_false_pairs=a['false_pairs'],fewer_false_pairs=int(d.sum()),relative_reduction=float(d.sum()/b['false_pairs']) if b['false_pairs'] else None,paired_sum_ci95=np.percentile(boot,[2.5,97.5]).tolist(),one_sided_p=float((1+np.count_nonzero(null>=d.sum()))/10001),candidate_true_retention=a['true_retention'],candidate_worst_seed_retention=a['worst_seed_retention'],baseline_true_retention=b['true_retention'],baseline_worst_seed_retention=b['worst_seed_retention'])
noise={m:compare([t for t in trials if t['mode']==m]) for m in p['noise']}
prev=0
for i,m in enumerate(sorted(['pair-shared','source-shared'],key=lambda m:noise[m]['one_sided_p'])):
 prev=max(prev,min(1,noise[m]['one_sided_p']*(2-i)));noise[m]['holm_p']=prev
bycell={k:compare(v) for k,v in cells.items()}
promoted=all(noise[m]['paired_sum_ci95'][0]>0 and noise[m]['holm_p']<.05 for m in ['pair-shared','source-shared']) and all(v['candidate_worst_seed_retention']>=.99 and v['fewer_false_pairs']>=0 for v in bycell.values())
result=dict(protocol=p,selection={k:selection[k] for k in ['baseline','candidate','strongest_unconstrained_baseline']},input_sha256=inputs,promoted=promoted,by_noise=noise,by_cell=bycell,all_methods=summaries,reference_comparisons={m:{mode:compare([t for t in trials if t['mode']==mode],m) for mode in p['noise']} for m in methods if m!=candidate},scope='Fresh noise seeds on fixed public catalogs; simulated reviewer errors, not humans or new merchants. Selection uses development only.')
(ROOT/'reports/repair-veto-study.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps({k:result[k] for k in ['selection','promoted','by_noise']},indent=2))
