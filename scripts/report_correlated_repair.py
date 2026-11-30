"""Select on development only, then report the frozen correlated-review comparison."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads((ROOT/p).read_text(encoding='utf8'))
protocol=read('reports/repair-correlated-protocol-v4.json')
parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['select','evaluation']);args=parser.parse_args()
phase='development' if args.phase=='select' else 'evaluation'
trials=[];inputs={}
for category in protocol[phase]['categories']:
    name=f'reports/repair-correlated-v4-{phase}-{category}.json'
    report=read(name);assert len(report['trials'])==len(protocol[phase]['seeds'])*len(protocol['noise'])
    assert report['protocol']==protocol
    trials.extend(report['trials']);inputs[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
methods=sorted(trials[0]['methods'])
cells={f'{c}/{m}':[t for t in trials if t['category']==c and t['mode']==m] for c in protocol[phase]['categories'] for m in protocol['noise']}

def aggregate(method,rows):
    tp=sum(t['methods'][method]['true_pairs'] for t in rows);fp=sum(t['methods'][method]['false_pairs'] for t in rows)
    itp=sum(t['initial']['true_pairs'] for t in rows);ifp=sum(t['initial']['false_pairs'] for t in rows)
    return {'true_pairs':tp,'false_pairs':fp,'initial_true_pairs':itp,'initial_false_pairs':ifp,
            'true_retention':tp/max(1,itp),'false_fraction':fp/max(1,ifp),
            'macro_entity_retention':sum(t['methods'][method]['macro_entity_recall'] for t in rows)/max(1e-12,sum(t['initial']['macro_entity_recall'] for t in rows)),
            'worst_seed_true_retention':min(t['methods'][method]['true_pairs']/max(1,t['initial']['true_pairs']) for t in rows),
            'seeds_below_95pct_retention':sum(t['methods'][method]['true_pairs']<.95*t['initial']['true_pairs'] for t in rows),
            'seeds_with_no_remaining_false_pairs':sum(t['methods'][method]['false_pairs']==0 for t in rows),
            'judgments':sum(t['methods'][method]['judgments'] for t in rows),
            'audited_bridges':sum(t['methods'][method]['audited_bridges'] for t in rows)}

summaries={m:{'cells':{k:aggregate(m,rows) for k,rows in cells.items()},'pooled':aggregate(m,trials)} for m in methods}
for m,s in summaries.items():
    s['eligible']=all(v['true_retention']>=.95 for v in s['cells'].values())
    s['selection_score']=float(np.mean([v['false_fraction'] for v in s['cells'].values()]))

if args.phase=='select':
    def best(diverse):
        options=[m for m,s in summaries.items() if s['eligible'] and (m.endswith('/diverse')==diverse)]
        if not options:raise ValueError('No eligible policy; preserve failure and revise development only')
        return min(options,key=lambda m:(summaries[m]['selection_score'],summaries[m]['pooled']['false_pairs'],m))
    output={'protocol_sha256':hashlib.sha256((ROOT/'reports/repair-correlated-protocol-v4.json').read_bytes()).hexdigest(),
            'baseline':best(False),'candidate':best(True),'input_sha256':inputs,'development':summaries,
            'scope':'Selection uses only five development seeds in camera and notebook, never monitor or evaluation seeds.'}
    dest=ROOT/'reports/repair-correlated-selection.json'
    if dest.exists():raise FileExistsError('Selection is immutable; create a new protocol for a new selection')
    dest.write_text(json.dumps(output,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:output[k] for k in ['baseline','candidate']}));raise SystemExit

selection=read('reports/repair-correlated-selection.json');baseline=selection['baseline'];candidate=selection['candidate']
assert selection['protocol_sha256']==hashlib.sha256((ROOT/'reports/repair-correlated-protocol-v4.json').read_bytes()).hexdigest()

def comparison(rows,other=baseline,seed=20261130):
    rng=np.random.default_rng(seed)
    groups=[[t for t in rows if t['category']==c] for c in sorted({t['category'] for t in rows})]
    deltas=[np.array([t['methods'][other]['false_pairs']-t['methods'][candidate]['false_pairs'] for t in g]) for g in groups]
    boot=sum(d[rng.integers(0,len(d),size=(10000,len(d)))].sum(axis=1) for d in deltas)
    flat=np.concatenate(deltas);observed=int(flat.sum())
    null=(rng.choice([-1,1],size=(10000,len(flat)))*flat).sum(axis=1)
    a=aggregate(candidate,rows);b=aggregate(other,rows)
    return {'baseline':other,'candidate':candidate,'baseline_false_pairs':b['false_pairs'],'candidate_false_pairs':a['false_pairs'],
            'fewer_false_pairs':observed,'relative_reduction':observed/b['false_pairs'] if b['false_pairs'] else None,
            'paired_sum_ci95':[float(x) for x in np.percentile(boot,[2.5,97.5])],
            'one_sided_p':float((1+np.count_nonzero(null>=observed))/10001),
            'candidate_true_retention':a['true_retention'],'baseline_true_retention':b['true_retention'],
            'candidate_macro_entity_retention':a['macro_entity_retention'],'baseline_macro_entity_retention':b['macro_entity_retention'],
            'candidate_worst_seed_retention':a['worst_seed_true_retention'],'candidate_low_retention_seeds':a['seeds_below_95pct_retention']}

by_noise={m:comparison([t for t in trials if t['mode']==m]) for m in protocol['noise']}
ordered=sorted(by_noise,key=lambda m:by_noise[m]['one_sided_p']);previous=0
for i,m in enumerate(ordered):
    previous=max(previous,min(1,by_noise[m]['one_sided_p']*(len(ordered)-i)));by_noise[m]['holm_p']=previous
by_cell={k:comparison(rows) for k,rows in cells.items()}
strongest={}
for k,rows in cells.items():
    eligible=[m for m,s in summaries.items() if not m.endswith('/diverse') and s['cells'][k]['true_retention']>=.95]
    best=min(eligible,key=lambda m:(summaries[m]['cells'][k]['false_pairs'],-summaries[m]['cells'][k]['true_pairs'],m))
    strongest[k]=comparison(rows,best)
promoted=(all(v['paired_sum_ci95'][0]>0 and v['holm_p']<.05 for v in by_noise.values())
          and all(v['candidate_true_retention']>=.95 and v['fewer_false_pairs']>=0 for v in by_cell.values()))
output={'protocol':protocol,'selection':{'candidate':candidate,'baseline':baseline},'input_sha256':inputs,'promoted':promoted,
        'uncertainty':'10,000 paired bootstrap replicates, stratified by category, over simulation seeds; paired sign-flip one-sided tests with Holm correction across three noise modes. These intervals do not represent unseen merchants or humans.',
        'by_noise':by_noise,'by_cell':by_cell,'posthoc_strongest_baseline_by_cell':strongest,'all_methods':summaries}
stress={}
for category in protocol['evaluation']['categories']:
    name=f'reports/repair-identity-stress-{category}.json';rows=read(name)['trials'];assert len(rows)==5
    stress[category]={'baseline':aggregate(baseline,rows),'candidate':aggregate(candidate,rows),'seeds':5}
    inputs[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
output['identity_stress']={'scope':'Additional descriptive negative control, five seeds per domain, frozen separately at 85da855 before its outcomes. Errors follow gold-identity pairs across aliases and sources; labels are used only by the simulator. No superiority claim from this small diagnostic.', 'categories':stress}
(ROOT/'reports/repair-correlated-study.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf8')
lines=['# Repair under correlated reviewer mistakes','',f'Frozen candidate: **{candidate}**. Development-selected strongest baseline: **{baseline}**. Promotion rule passed: **{promoted}**.','',
       'Each method receives the same initial graph, at most 512 revealed neural calls, and 96 additional judgments. Three noise mechanisms have 3% marginal error: independent errors, 2% persistent pair-content misconceptions plus residual independent noise, and 2% persistent source-pair misconceptions plus residual noise.','',
       '| Domain / error model | Baseline false pairs | Candidate false pairs | Fewer (%) | Candidate true-pair retention | Paired 95% interval, fewer false pairs |','|---|---:|---:|---:|---:|---|']
for k,v in by_cell.items():
    reduction=f"{100*v['relative_reduction']:.1f}%" if v['relative_reduction'] is not None else 'n/a (zero baseline)'
    lines.append(f"| {k} | {v['baseline_false_pairs']:,} | {v['candidate_false_pairs']:,} | {reduction} | {100*v['candidate_true_retention']:.2f}% | {v['paired_sum_ci95'][0]:.1f} to {v['paired_sum_ci95'][1]:.1f} |")
lines+=['','## Identity-wide misconception negative control','',output['identity_stress']['scope'],'',
        '| Domain | Baseline false pairs | Candidate false pairs | Candidate true-pair retention |','|---|---:|---:|---:|']
for c,v in stress.items():lines.append(f"| {c} | {v['baseline']['false_pairs']:,} | {v['candidate']['false_pairs']:,} | {100*v['candidate']['true_retention']:.2f}% |")
lines+=['','This condition tests the limit of evidence diversification: changing listing aliases does not create independent evidence when the misconception follows the underlying product identities. All diagnostic outcomes remain visible.','',
        '## Stronger comparisons and limitations','',
        'The JSON report includes every baseline and a deliberately demanding post-hoc best baseline for each domain/error cell. This latter comparator is selected using evaluation outcomes and is descriptive, not deployable selection. Negative results are retained.','',
        'Camera and notebook were used for development; monitor was reserved for repair transfer evaluation, although earlier project graph studies used that dataset. No model or threshold was fitted on repair evaluation labels. Simulation seeds are independent replicates, not additional real datasets. Shared source mistakes are a stress model, not an empirically measured human error distribution.','',
        output['uncertainty'],'',
        'Question selection with noisy crowds is established research: [PERC](https://arxiv.org/abs/1701.08288) and [fault-tolerant ER](https://arxiv.org/abs/1512.00537). This experiment does not establish a head-to-head advantage over those algorithms.']
(ROOT/'reports/repair-correlated-study.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
print(json.dumps({'promoted':promoted,'by_noise':by_noise},indent=2))
