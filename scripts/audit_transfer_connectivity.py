"""Measure the ceiling of the frozen candidate graph, without changing rankings."""
import json
from collections import Counter
from math import comb
from pathlib import Path
from cataloggraph.data import write_json

root=Path('experiments/transfer-catalogs')
report={'definition':'Oracle ceiling: retain only gold-positive candidate edges, then compute connected components. Labels are used for evaluation only, never candidate generation or scoring.','categories':{}}
for category in ['camera','notebook']:
    rows=json.loads((root/f'{category}.json').read_text(encoding='utf8'))
    edges=json.loads((root/f'{category}-candidates.json').read_text())['edges']
    labels={r['id']:r['entity_id'] for r in rows};parent={k:k for k in labels}
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    for edge in edges:
        if labels[edge['a']]==labels[edge['b']]:parent[find(edge['a'])]=find(edge['b'])
    sizes=Counter(find(k) for k in labels);gold=Counter(labels.values())
    reachable=sum(comb(n,2) for n in sizes.values());total=sum(comb(n,2) for n in gold.values())
    entity_components={e:set() for e in gold}
    for ident,entity in labels.items():entity_components[entity].add(find(ident))
    report['categories'][category]={'records':len(rows),'candidate_pairs':len(edges),'possible_pairs':comb(len(rows),2),'candidate_fraction':len(edges)/comb(len(rows),2),'oracle_reachable_positive_pairs':reachable,'all_positive_pairs':total,'oracle_pair_recall':reachable/total,'fully_connected_entities':sum(len(c)==1 for c in entity_components.values()),'entities':len(gold),'minimum_positive_reviews_for_oracle':len(rows)-len(sizes)}
write_json('reports/transfer-connectivity.json',report)
print(json.dumps(report,indent=2))
