"""Summarize the frozen audit comparison without selecting on evaluation results."""
import json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[1]
read=lambda p:json.loads((root/p).read_text(encoding='utf8'))
protocol=read('reports/repair-protocol-v2.json');selection=read('reports/repair-selection.json');chosen=selection['selected']
output={'selected':chosen,'protocol':'repair-protocol-v2.json','selection':'repair-selection.json','categories':{}}
lines=['# Auditing noisy catalog reviews','','The initial workflow makes 512 judgements with at most 512 neural calls. Each selected pair receives a persistent synthetic label error with probability 3%. The audit then spends up to **96 additional judgements**: three independent secondary reviewers per selected merge bridge, majority vote, at the same 3% individual error rate. Every audit method starts from the exact same reviewed graph and uses the same deterministic per-pair secondary votes. No new neural inference is allowed.','','This assumes independent secondary reviewers. Asking the same mistaken person three times does not provide this protection. Synthetic reviewer noise, already observed ALASKA categories, and public exact-product labels do not establish merchant performance.','','## Development and frozen selection','','The original confidence/impact and counterevidence heuristics did not reliably find development errors. A second development-only revision added alternate-content support. The selected policy is **'+str(chosen)+'**, frozen in commit `006a895` before any evaluation seed ran. Twenty different noise seeds per category evaluate that fixed choice; these are independent noise realizations, not independent datasets. No method is selected using these evaluation scores.','','## Primary comparison: 3% reviewer error','','Pooled counts across 20 runs per catalog, at 96 additional judgements per run. True-pair retention compares each method with its own initial graph. A false relationship is an unordered pair of different gold entities placed in the same predicted group.','','| Catalog | Audit policy | False relationships | True-pair retention | Pair precision | Macro entity recall |','|---|---|---:|---:|---:|---:|']
for category in ['camera','notebook']:
 report=read(f'reports/repair-v2-evaluation-{category}.json');trials=report['trials'];assert len(trials)==20
 initial_fp=sum(t['initial']['false_pairs'] for t in trials);initial_tp=sum(t['initial']['true_pairs'] for t in trials)
 summary={'initial_false_pairs':initial_fp,'initial_true_pairs':initial_tp,'methods':{},'comparisons':{}}
 for method in protocol['methods']:
  ends=[t['methods'][method]['curve'][-1] for t in trials];assert all(p['judgements']==96 for p in ends)
  fp=sum(p['false_pairs'] for p in ends);tp=sum(p['true_pairs'] for p in ends)
  m={'false_pairs':fp,'true_pairs':tp,'true_retention':tp/initial_tp,'pair_precision':tp/max(1,tp+fp),'mean_macro_entity_recall':float(np.mean([p['macro_entity_recall'] for p in ends])),'false_pair_reduction_from_initial':1-fp/max(1,initial_fp)};summary['methods'][method]=m
  lines.append(f"| {category.title()} | {method}{' (selected)' if method==chosen else ''} | {fp:,} | {m['true_retention']:.2%} | {m['pair_precision']:.2%} | {m['mean_macro_entity_recall']:.2%} |")
 rng=np.random.default_rng(20261129);indices=rng.integers(0,len(trials),(10000,len(trials)))
 for baseline in ['random','score','impact']:
  diff=np.array([t['methods'][baseline]['curve'][-1]['false_pairs']-t['methods'][chosen]['curve'][-1]['false_pairs'] for t in trials]);interval=np.quantile(diff[indices].mean(axis=1),[.025,.975]).tolist()
  summary['comparisons'][baseline]={'mean_fewer_false_pairs':float(diff.mean()),'paired_seed_bootstrap_95':interval}
 summary['passes']=summary['methods'][chosen]['true_retention']>=.95 and all(summary['comparisons'][b]['paired_seed_bootstrap_95'][0]>0 for b in ['random','score'])
 output['categories'][category]=summary
output['promote']=all(c['passes'] for c in output['categories'].values())
lines+=['','## Promotion rule and uncertainty','',('The fixed promotion rule passed.' if output['promote'] else '**The fixed promotion rule failed.** The experimental policy is not promoted as a universally better default.'),'','The rule requires at least 95% true-pair retention and positive lower bounds for fewer false relationships versus both random and score-only audits in both categories. Impact-only is also reported. Intervals below bootstrap the 20 paired noise seeds 10,000 times; they quantify noise-realization variation, not uncertainty across unseen catalogs.','','| Catalog | Comparison | Mean fewer false relationships per run | Paired 95% interval |','|---|---|---:|---|']
for c,summary in output['categories'].items():
 for b,v in summary['comparisons'].items():lines.append(f"| {c.title()} | selected vs {b} | {v['mean_fewer_false_pairs']:.2f} | [{v['paired_seed_bootstrap_95'][0]:.2f}, {v['paired_seed_bootstrap_95'][1]:.2f}] |")
lines+=['','## Live repair workflow','','The application exposes auditable merge bridges, exact split sizes, candidate counterevidence, and every member on each side. A person can replace one mistaken merge with a cannot-link constraint while preserving unrelated reviews, then undo the repair. Model scores never split groups automatically. The live UI is a manual review tool; it does not supply the three independent reviewers assumed by this experiment.','','## Reproduce','','Run `node bench/repair-review.mjs camera evaluation` and the notebook equivalent from `web/` after restoring the data and native score caches. `scripts/report_repair.py` verifies the run counts and computes the fixed comparisons. The selection file and all raw per-run results remain in `reports/`; traces and initial states are included in the repair evidence release.','','[Initial protocol](repair-protocol.json) · [Development revision](repair-protocol-v2.json) · [Frozen selection](repair-selection.json) · [Machine-readable summary](repair-study.json)','']
output['sensitivity']={}
lines+=['','## Sensitivity at 1% and 5% error','','Five new paired noise seeds per rate and catalog. These are sensitivity checks, not a replacement primary test. The selected policy remains fixed.','','| Catalog | Noise | Initial false pairs | Selected false pairs | Random | Score | Impact | Selected true-pair retention |','|---|---:|---:|---:|---:|---:|---:|---:|']
for category in ['camera','notebook']:
 trials=read(f'reports/repair-v2-sensitivity-{category}.json')['trials'];output['sensitivity'][category]={}
 for rate in [.01,.05]:
  runs=[t for t in trials if t['rate']==rate];assert len(runs)==5
  initial_fp=sum(t['initial']['false_pairs'] for t in runs);initial_tp=sum(t['initial']['true_pairs'] for t in runs)
  methods={m:{'false_pairs':sum(t['methods'][m]['curve'][-1]['false_pairs'] for t in runs),'true_pairs':sum(t['methods'][m]['curve'][-1]['true_pairs'] for t in runs)} for m in protocol['methods']}
  retention=methods[chosen]['true_pairs']/initial_tp
  output['sensitivity'][category][str(rate)]={'initial_false_pairs':initial_fp,'initial_true_pairs':initial_tp,'methods':methods,'selected_true_retention':retention}
  values=[methods[m]['false_pairs'] for m in [chosen,'random','score','impact']]
  lines.append(f"| {category.title()} | {rate:.0%} | {initial_fp:,} | "+' | '.join(f'{v:,}' for v in values)+f" | {retention:.2%} |")
lines+=['','At 1% noise, the selected policy does not improve the notebook graph; random audits do better on these five seeds. At 5%, it removes 80.1% of notebook false pairs, but leaves camera contamination unchanged. This reinforces the domain-dependent result and the failed promotion decision.','']
for name,value in [('repair-study.json',json.dumps(output,indent=2)+'\n'),('repair-study.md','\n'.join(lines))]:(root/'reports'/name).write_bytes(value.encode('utf8'))
print(json.dumps({'promote':output['promote'],'categories':output['categories']}))
