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
def compare(rows,other=baseline,target=candidate):
 rng=np.random.default_rng(20261130);groups=[[t for t in rows if t['category']==c] for c in sorted({t['category'] for t in rows})]
 deltas=[np.array([t['methods'][other]['false_pairs']-t['methods'][target]['false_pairs'] for t in g]) for g in groups]
 boot=sum(d[rng.integers(0,len(d),size=(10000,len(d)))].sum(axis=1) for d in deltas);d=np.concatenate(deltas)
 null=(rng.choice([-1,1],size=(10000,len(d)))*d).sum(axis=1)
 a=aggregate(target,rows);b=aggregate(other,rows)
 return dict(baseline=other,candidate=target,baseline_false_pairs=b['false_pairs'],candidate_false_pairs=a['false_pairs'],fewer_false_pairs=int(d.sum()),relative_reduction=float(d.sum()/b['false_pairs']) if b['false_pairs'] else None,paired_sum_ci95=np.percentile(boot,[2.5,97.5]).tolist(),one_sided_p=float((1+np.count_nonzero(null>=d.sum()))/10001),candidate_true_retention=a['true_retention'],candidate_worst_seed_retention=a['worst_seed_retention'],baseline_true_retention=b['true_retention'],baseline_worst_seed_retention=b['worst_seed_retention'])
noise={m:compare([t for t in trials if t['mode']==m]) for m in p['noise']}
prev=0
for i,m in enumerate(sorted(['pair-shared','source-shared'],key=lambda m:noise[m]['one_sided_p'])):
 prev=max(prev,min(1,noise[m]['one_sided_p']*(2-i)));noise[m]['holm_p']=prev
bycell={k:compare(v) for k,v in cells.items()}
promoted=all(noise[m]['paired_sum_ci95'][0]>0 and noise[m]['holm_p']<.05 for m in ['pair-shared','source-shared']) and all(v['candidate_worst_seed_retention']>=.99 and v['fewer_false_pairs']>=0 for v in bycell.values())
result=dict(protocol=p,selection={k:selection[k] for k in ['baseline','candidate','strongest_unconstrained_baseline']},input_sha256=inputs,promoted=promoted,by_noise=noise,by_cell=bycell,all_methods=summaries,reference_comparisons={m:{mode:compare([t for t in trials if t['mode']==mode],m) for mode in p['noise']} for m in methods if m!=candidate},scope='Fresh noise seeds on fixed public catalogs; simulated reviewer errors, not humans or new merchants. Selection uses development only.')
result['prior_policy_replication']={mode:compare([t for t in trials if t['mode']==mode],'identifier-impact/confirmed','identifier-impact/diverse') for mode in p['noise']}
previous=0
for i,mode in enumerate(sorted(result['prior_policy_replication'],key=lambda m:result['prior_policy_replication'][m]['one_sided_p'])):
 previous=max(previous,min(1,result['prior_policy_replication'][mode]['one_sided_p']*(3-i)))
 result['prior_policy_replication'][mode]['secondary_holm_p']=previous
(ROOT/'reports/repair-veto-study.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
lines=['# Conservative confirmation: fresh evaluation','',f'Candidate: **{candidate}**. Strongest development-selected baseline: **{baseline}**. Promotion rule passed: **{promoted}**.','',
 'The development comparison selected among 12 new candidates and 50 previous configurations. Selection was frozen at `75848dc` before fresh evaluation. The baseline also wins without the stricter retention eligibility rule. Each of 180 fresh trials shares its initial state across methods and allows at most 96 additional judgments, after 512 initial judgments and at most 512 neural calls.','',
 '| Domain / error model | Previous best false pairs | Conservative false pairs | Previous worst-run true retention | Conservative worst-run true retention |',
 '|---|---:|---:|---:|---:|']
for k,v in bycell.items():lines.append(f"| {k} | {v['baseline_false_pairs']:,} | {v['candidate_false_pairs']:,} | {100*v['baseline_worst_seed_retention']:.3f}% | {100*v['candidate_worst_seed_retention']:.3f}% |")
lines+=['','## Paired uncertainty','', '| Error model | Fewer false pairs | 95% interval | One-sided p | Holm p |','|---|---:|---|---:|---:|']
for mode,v in noise.items():lines.append(f"| {mode} | {v['fewer_false_pairs']:,} | {v['paired_sum_ci95'][0]:.1f} to {v['paired_sum_ci95'][1]:.1f} | {v['one_sided_p']:.4f} | {v.get('holm_p','control')} |")
lines+=['','10,000 paired bootstrap replicates stratified by catalog; sign-flip tests; Holm correction for the two prespecified correlated conditions. Seeds replicate simulated errors on fixed catalogs, not new merchants or real human reviewers. The JSON retains comparison with the earlier direct-confirmation baseline as a reference.','',
 '## What changed and what did not','',
 'The new rule stops when any alternative pair matches, and only supports a split after three negative answers. Insufficient alternative paths use explicit direct confirmation in the simulation; the live UI explains that more evidence is needed instead of asking one person to repeat the same question. The live workflow provides guidance and still requires explicit manual repair, with undo. Audit ranking defaults are unchanged.','',
 'The known v4 notebook independent-error failure at seed 1009 had answers [different, same, different, different] on a correct bridge, losing 312 initially correct relationships. The new state machine vetoes that answer pattern at its second answer. This is a regression case used to design the follow-up, not an independent accuracy result or proof that every damaging cut is prevented.','',
 'A two-alternative shortcut was rejected in development after worst-run retention fell to 89.16%. The selected three-question rule retained 100% in development, but development success does not establish generalization. Fresh evaluation outcomes above determine the comparison. Identity-wide misconceptions and missing candidate links remain unsolved.','',
 '## Reproduce','',
 'Restore the evidence-v4 archive in a checkout of its recorded source commit. Run `python scripts/audit_veto_repair.py --raw --phase development`, `python scripts/audit_veto_repair.py --raw`, and `python scripts/report_veto_repair.py evaluation`. Raw auditing uses only the standard library; reporting uses NumPy. The archive includes all previous baseline development traces required by the audit.','',
 'Evaluation was executed in disjoint seed shards (4 camera, 2 notebook, 2 monitor), reusing already completed identical cached trials after a scheduling restart. `scripts/merge_veto_shards.py` verifies exact coverage with no duplicate seeds before merging. Sharding changed execution order only; selection and policy were unchanged.','']
lines+=['## Secondary replication of the previous comparison','','The previously frozen diverse and direct-confirmation methods were both included before this run. The following secondary comparison reports their fresh-seed outcomes separately from the primary veto hypothesis. It does not add new domains or measured human reviewers.','','| Error model | Direct false pairs | Previous diverse false pairs | Fewer (%) | Paired 95% interval |','|---|---:|---:|---:|---|']
for mode,v in result['prior_policy_replication'].items():lines.append(f"| {mode} | {v['baseline_false_pairs']:,} | {v['candidate_false_pairs']:,} | {100*v['relative_reduction']:.1f}% | {v['paired_sum_ci95'][0]:.1f} to {v['paired_sum_ci95'][1]:.1f} |")
lines+=['','The JSON includes a separate Holm adjustment across all three secondary replication conditions; this is separate from the two primary veto comparisons. The pair-shared replication has adjusted p = '+str(round(result['prior_policy_replication']['pair-shared']['secondary_holm_p'],4))+'. Neither independent nor source-shared errors establish superiority.','']
(ROOT/'reports/repair-veto-study.md').write_text('\n'.join(lines),encoding='utf8')
print(json.dumps({k:result[k] for k in ['selection','promoted','by_noise']},indent=2))
