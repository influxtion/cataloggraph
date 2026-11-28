"""Export public ALASKA examples without exposing gold labels to the application."""
import csv
import json
from collections import defaultdict
from pathlib import Path

catalog=defaultdict(list)
for line in Path('data/alaska/test.jsonl').read_text(encoding='utf8').split('\n'):
    if not line.strip():
        continue
    row=json.loads(line)
    catalog[row['entity_id']].append(row)
selected=[]
for key in sorted(catalog):
    if len(catalog[key])>=3:
        selected.extend(catalog[key][:3])
    if len(selected)>=30:
        break
with Path('web/dist/sample.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['id','title','brand','description','source'],extrasaction='ignore')
    w.writeheader()
    w.writerows(selected)
print(f'Exported {len(selected)} public listings; labels excluded.')
