"""Report the fixed expanded-candidate/active-query combination, including failures."""
import json
from pathlib import Path
read=lambda name:json.loads(Path('reports',name+'.json').read_text())
r=read('expanded-adaptive');original=read('impact-refinement');blocking=read('blocking-ablation')
lines=['# Expanded search with adaptive review','',
'This exploratory combination uses the previously evaluated code-bridge candidate pool and the same frozen WDC-trained native INT8 v2 matcher. The three policies and recommendation rule were committed in `ee0ec8f` before replay. Model weights, gate threshold, confidence buckets and query formula were not tuned. Human feedback is perfect; neural scores are revealed from the frozen cache only when requested. This is not fresh inference timing or an independent test.','',
'Every method receives 512 human reviews. Neural methods receive at most 512 neural calls; the fast-only baseline receives none. Targeted refinement orders queries by fast score times the product of confirmed component sizes. The application already exposes expanded search as an explicit, reversible option.','',
'| Catalog | Candidate search / review policy | Correct reviews | Relationships | Neural calls | Groups | Macro entity recall |','|---|---|---:|---:|---:|---:|---:|']
labels={'cheap-coverage':'Expanded / fast coverage','progressive-coverage':'Expanded / progressive coverage','targeted':'Expanded / targeted coverage'}
for category,methods in r['categories'].items():
    for key,result in {'original':original['categories'][category],**methods}.items():
        p=result['curve'][-1];a=result['coverage_audit'];label='Original / targeted coverage' if key=='original' else labels[key]
        lines.append(f"| {category.title()} | {label} | {p['correct_reviews']} | {p['implied_positive_pairs']:,} | {p['neural_calls']} | {p['nontrivial_groups']} | {a['macro_entity_pair_recall']:.2%} |")
lines+=['','## Fixed recommendation rule','',
'Expanded targeted mode is recommended only if **both catalogs** recover at least as many relationships as original targeted mode, retain at least 95% of its correct reviews and macro entity recall, and remain within 512 neural calls. The rule was declared before this replay.','',
('The combined rule passed. Expanded targeted review is a useful optional workflow on these measured catalogs; it is still not a guarantee on an arbitrary merchant catalog.' if r['recommend'] else 'The combined rule failed. Standard candidate search remains the default recommendation; expanded search remains an explicit option for inspecting missed candidates. All gains and regressions are retained below.'),'',
'| Catalog | Pair coverage | Correct-review retention | Macro-recall retention | Neural budget |','|---|---|---|---|---|']
for category,checks in r['recommendation_checks'].items():lines.append('| '+category.title()+' | '+' | '.join('Pass' if checks[k] else 'Fail' for k in ['pair_coverage','correct_reviews','macro_recall','neural_budget'])+' |')
lines+=['','A confirmed n-listing group contributes n(n−1)/2 relationships. This pair-weighted metric favors large products; macro entity recall gives equal weight to true entities with at least two listings. Neither is a merchant productivity measurement. The reports retain per-entity recovered counts so concentration can be inspected.','',
'## Reproduce','',
'Download the numerical evidence and prepare the source catalog records as described in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md), then run:','',
'```sh','cd web','node bench/expanded-adaptive.mjs','cd ..','python scripts/report_expanded_adaptive.py','```','',
'[All budgets and per-entity results](expanded-adaptive.json) · [Original adaptive study](adaptive-review-study.md) · [Candidate coverage ablation](blocking-ablation.json)','']
Path('reports/expanded-adaptive-study.md').write_text('\n'.join(lines),encoding='utf8')
print('Expanded-search recommendation:',r['recommend'])
