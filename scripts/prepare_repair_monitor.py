"""Prepare a third repair domain without using its labels for selection."""
import json
from pathlib import Path
from cataloggraph.data import sha256

source=Path('data/alaska/test.jsonl')
records=[json.loads(line) for line in source.read_text(encoding='utf8').split('\n') if line.strip()]
for row in records:row['description']=row.get('description','')[:1600]
target=Path('experiments/transfer-catalogs/monitor.json')
target.write_text(json.dumps(records),encoding='utf8')
Path('reports/repair-monitor-data.json').write_text(json.dumps({
    'source':str(source),'source_sha256':sha256(source),'prepared_sha256':sha256(target),
    'records':len(records),'entities':len({r['entity_id'] for r in records}),
    'scope':'Existing entity-disjoint ALASKA monitor test partition; not used for repair selection. Earlier graph studies used this dataset, so this is transfer across repair domains, not an untouched dataset.'
},indent=2)+'\n',encoding='utf8')
print(len(records),'monitor records prepared; no repair outcomes evaluated.')
