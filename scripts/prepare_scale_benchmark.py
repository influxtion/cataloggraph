import json
from pathlib import Path
from cataloggraph.data import table
rows = list(table('B').values())[:5000]
out = Path('experiments/browser-scale/records.json')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps([{k: str(r.get(k,''))[:1600] for k in ('id','title','brand','description')} for r in rows]), encoding='utf8')
print(f'Wrote {len(rows)} real WDC reference listings')
