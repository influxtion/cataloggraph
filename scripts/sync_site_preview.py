"""Mirror the research pages into the existing private Sites checkout.

The inference workspace is hosted on GitHub Pages; preview links point there.
The checkout must first be opened using the Sites source helper.
"""
import json
import shutil
from pathlib import Path

root=Path(__file__).resolve().parents[1]
source=root/'web/dist';checkout=root/'artifacts/site-source/.sites-checkout'
manifest=json.loads((checkout/'.openai/hosting.json').read_text())
assert manifest['project_id']=='appgprj_6b0a258b763481919ffb2b9fb6915522'
target=checkout/'dist';target.mkdir(exist_ok=True)
for name in ['index.html','app.js','reference.js','style.css','demo.json','wdc-overlap-audit.json','evidence.html','evidence.js','evidence.css','review.css']:
    shutil.copyfile(source/name,target/name)
    if name.endswith('.html'):
        text=(target/name).read_text(encoding='utf8').replace('href="review.html"','href="https://influxtion.github.io/cataloggraph/review.html"')
        (target/name).write_text(text,encoding='utf8')
shutil.copytree(source/'evidence-data',target/'evidence-data',dirs_exist_ok=True)
print('Prepared research preview with links to the public live workspace.')
