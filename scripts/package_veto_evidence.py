"""Package all veto-policy outcomes, including baseline development traces."""
import hashlib,json,subprocess,zipfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
read=lambda p:json.loads((root/p).read_text(encoding='utf8'))
p=read('reports/repair-veto-protocol.json');selection=read('reports/repair-veto-selection.json')
assert selection['proceed_to_evaluation']
for phase in ['development','evaluation']:
 for c in p[phase]['categories']:
  r=read(f'reports/repair-veto-{phase}-{c}.json')
  expected={(m,s) for m in p['noise'] for s in p[phase]['seeds']}
  assert len(r['trials'])==len(expected) and {(t['mode'],t['seed']) for t in r['trials']}==expected
  assert all(len(t['methods'])==(62 if phase=='development' else 3) for t in r['trials'])
assert (root/'reports/repair-veto-study.json').exists()
files=set((root/'reports').glob('repair-veto*.json'))
files.update((root/'experiments/repair-veto').rglob('*.json'))
files.update((root/'experiments/repair-correlated-v4/development').glob('*.json'))
files.update((root/'experiments/repair-correlated-v4').glob('*-labels.json'))
files.update((root/'experiments/repair-correlated-v4').glob('*-sources.json'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=root).strip()
manifest=dict(source_commit=commit,selection_commit='75848dc',scope='All veto development and fresh evaluation traces, previous baseline development traces, public benchmark identity and source maps. Normalized listing text occurs in content keys; upstream terms apply. No credentials or model weights.',files={f.relative_to(root).as_posix():dict(sha256=sha(f),bytes=f.stat().st_size) for f in sorted(files)})
target=root/'artifacts/cataloggraph-evidence-v4.zip'
if target.exists():raise FileExistsError('Immutable archive already exists')
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for f in sorted(files):z.write(f,f.relative_to(root).as_posix())
 z.writestr('EVIDENCE-V4-MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None
 for name,info in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==info['sha256']
result=dict(file=target.name,source_commit=commit,sha256=sha(target),bytes=target.stat().st_size,files=len(files))
(root/'reports/evidence-release-v4.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
