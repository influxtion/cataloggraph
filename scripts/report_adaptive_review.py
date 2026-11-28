"""Summarize all replay policies, including concentration and cost tradeoffs."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

read=lambda name:json.loads(Path('reports',name+'.json').read_text())
base=read('progressive-review');target=read('impact-refinement')
labels={'cheap-score':'Fast / score','cheap-coverage':'Fast / coverage','full-score':'Full neural / score','full-coverage':'Full neural / coverage','progressive-score':'Progressive / score','progressive-coverage':'Progressive / coverage','targeted':'Targeted / coverage'}
audit={}
lines=['# Adaptive review study','',
'The live application uses confirmed groups to choose which pair to score and review next. No model score automatically merges listings. Positive human decisions join components; negative decisions propagate cannot-link constraints across components. This study replays the same pure JavaScript queue functions used by the app.','',
'## Protocol','',
'The original WDC-trained INT8 v2 model, feature classifier, thresholds and ALASKA candidate sets are frozen. At reviews 1, 26, …, 501, progressive policies reveal up to 25 previously unscored pairs, with a maximum of 512 neural calls. Exact-content results are cached. The targeted policy chooses eligible queries by `fast score × size(component A) × size(component B)`. Coverage review order uses neural-positive / unknown / neural-negative tiers, then 0.05-wide confidence buckets, then component-size product. Every policy has the same human review budget and receives perfect human labels only after selecting a pair.','',
'This is an exploratory follow-up on previously inspected camera and notebook catalogs. The targeted formula was committed before its replay, but this is not an independent blind test. Native INT8 probabilities were precomputed and revealed on demand: neural-call counts measure algorithmic cost, not fresh browser latency. Full-neural references spend all their calls before reviews; fast-only baselines spend none.','',
'## Results at 512 human reviews','',
'| Catalog | Policy | Correct reviews | True relationships | Neural calls | Groups | Macro entity recall |','|---|---|---:|---:|---:|---:|---:|']
fig,axes=plt.subplots(2,2,figsize=(11,8.3));fig.patch.set_facecolor('#f6f8f7')
styles={'cheap-coverage':('#3879aa','Fast / coverage'),'progressive-score':('#8c8275','Progressive / score'),'progressive-coverage':('#b08a49','Progressive / coverage'),'targeted':('#137451','Targeted / coverage')}
for col,category in enumerate(['camera','notebook']):
    methods={**base['categories'][category],'targeted':target['categories'][category]}
    excluded=methods['targeted']['coverage_audit']['top_entity'];audit[category]={'excluded_entity':excluded,'policies':{}}
    for key,result in methods.items():
        p=result['curve'][-1];a=result['coverage_audit'];remaining=p['implied_positive_pairs']-a['per_entity_pairs'].get(excluded,0)
        audit[category]['policies'][key]={'pair_coverage_excluding_same_entity':remaining,'macro_entity_pair_recall':a['macro_entity_pair_recall'],'recovered_entities':a['recovered_entities'],'top_entity_pair_share':a['top_entity_pair_share']}
        lines.append(f"| {category.title()} | {labels[key]} | {p['correct_reviews']} | {p['implied_positive_pairs']:,} | {p['neural_calls']:,} | {p['nontrivial_groups']} | {a['macro_entity_pair_recall']:.2%} |")
    for key,(color,label) in styles.items():
        curve=methods[key]['curve'];x=[0]+[p['reviews'] for p in curve]
        for row,metric in enumerate(['implied_positive_pairs','correct_reviews']):
            ax=axes[row,col];ax.plot(x,[0]+[p[metric] for p in curve],marker='o',markersize=4,linewidth=2,color=color,label=label)
            ax.set_facecolor('#f6f8f7');ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15);ax.set_xticks([0,128,256,384,512]);ax.set_xlabel('Human reviews')
            ax.set_ylabel('Verified relationships' if row==0 else 'Correct reviewed merges')
            if row==0:ax.set_title(category.title(),loc='left',fontweight='bold')
    axes[0,col].legend(frameon=False,fontsize=8,loc='upper left')
lines+=['','A group of n confirmed listings implies n(n−1)/2 same-product relationships. This is useful transitive coverage, but large groups can dominate. Macro entity recall instead averages the recovered fraction within each ground-truth entity with at least two listings, weighting entities equally. “Groups” counts nontrivial confirmed components, which may include several fragments of one true product.','',
'## Concentration sensitivity','',
'For each catalog, remove the entity contributing the most relationships to the targeted policy **from every policy’s final coverage metric**. This is a post-hoc sensitivity analysis of the observed decisions, not a new replay without that entity and not a confidence interval.','',
'| Catalog | Targeted largest-entity share | Targeted remaining pairs | Progressive-score remaining pairs | Fast-coverage remaining pairs |','|---|---:|---:|---:|---:|']
for category,a in audit.items():
    p=a['policies'];lines.append(f"| {category.title()} | {p['targeted']['top_entity_pair_share']:.1%} | {p['targeted']['pair_coverage_excluding_same_entity']:,} | {p['progressive-score']['pair_coverage_excluding_same_entity']:,} | {p['cheap-coverage']['pair_coverage_excluding_same_entity']:,} |")
lines+=['','The targeted policy trades review breadth for larger connected groups. Its pair-coverage gain must not be described as the same gain in matching accuracy, correct individual reviews, distinct products reviewed, or merchant productivity. Perfect feedback is a strong assumption: a mistaken positive decision can contaminate a group. The live app exposes members, prevents known contradictions, supports undo, and invalidates affected decisions after edits; it cannot guarantee a reviewer is correct.','',
'## Reproduce','',
'Download the numerical evidence release and source datasets, prepare the frozen transfer scores, then run from `web/`:','',
'```sh','node bench/progressive-review.mjs','node bench/impact-refinement.mjs','cd ..','python scripts/report_adaptive_review.py','```','',
'See [all progressive policies](progressive-review.json), [targeted refinement](impact-refinement.json), [concentration audit](review-concentration.json), and the earlier [full-score policy comparison](review-policy-ablation.json). The earlier monitor experiment and its unfavorable comparison with model-code matching remain in [the graph study](graph-study.md).','']
if Path('reports/balanced-review.json').exists():
    balanced=read('balanced-review')
    lines+=['## Fixed exploration follow-up','',
    'After the concentration audit, one additional policy reserved five of each 25 neural queries and every fifth review for pairs between singleton components. The formula and promotion rule were committed in `5142dd1` before execution. Promotion required, on both catalogs: macro entity recall at least the progressive-coverage baseline, at least 90% of targeted pair coverage, and at least 95% of targeted correct reviews. No parameter sweep was run.','',
    '| Catalog | Correct reviews | Relationships | Neural calls | Groups | Macro entity recall |','|---|---:|---:|---:|---:|---:|']
    for category,result in balanced['categories'].items():
        p=result['curve'][-1];a=result['coverage_audit'];lines.append(f"| {category.title()} | {p['correct_reviews']} | {p['implied_positive_pairs']:,} | {p['neural_calls']} | {p['nontrivial_groups']} | {a['macro_entity_pair_recall']:.2%} |")
    lines+=['',('The fixed promotion rule passed.' if balanced['promote'] else 'The fixed promotion rule failed: camera relationship retention was below 90%, and notebook macro recall remained below the progressive-coverage baseline. The application retains the targeted policy. The exploration variant improved breadth and individual review yield, but did not meet the declared combined objective.'),
    'All outputs and promotion checks are retained in [the balanced-policy report](balanced-review.json). Reproduce with `node bench/balanced-review.mjs` from `web/`.','']
Path('reports/review-concentration.json').write_text(json.dumps(audit,indent=2)+'\n')
Path('reports/adaptive-review-study.md').write_text('\n'.join(lines),encoding='utf-8')
fig.suptitle('Adaptive queries recover more relationships — with a breadth tradeoff',x=.06,ha='left',fontweight='bold',fontsize=14)
fig.text(.06,.025,'Same 512-review cap; progressive and targeted neural policies use at most 512 model calls. Fast baseline uses zero.\nExploratory ALASKA replay with perfect human feedback and frozen native INT8 scores, not a merchant trial.\nAll policies and concentration sensitivity are reported. Lines join measured budgets.',fontsize=8,color='#53675e')
fig.tight_layout(rect=[.02,.11,1,.94])
for ext in ['png','svg']:fig.savefig(Path('reports/figures')/f'adaptive-review.{ext}',dpi=170,facecolor=fig.get_facecolor())
print(json.dumps(audit,indent=2))
