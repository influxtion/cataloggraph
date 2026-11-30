"""Archive follow-up evidence without replacing the immutable v1 release."""
import hashlib,json,subprocess,zipfile
from pathlib import Path

root=Path(__file__).resolve().parents[1]
files=set(root.joinpath('reports').glob('*.json'))
files={p for p in files if not p.name.startswith('evidence-release')}
files.update(root.joinpath('experiments/repair-v1').rglob('*.json'))
files.update(root.joinpath('experiments/dedupe-v1').glob('*.npy'))
files.update(root.joinpath('experiments/dedupe-v1').glob('*.npz'))
files.update(root.joinpath('experiments/dedupe-v1').glob('*.settings'))
files.update(root.joinpath('experiments/dedupe-v1').glob('*selection*.json'))
for p in root.joinpath('experiments/transfer-catalogs').glob('*native-scores.json'):files.add(p)
for name in ['reports/dedupe-comparison.json','reports/group-optimization.json','reports/repair-study.json']:
    if not (root/name).exists():raise RuntimeError('Incomplete evidence: '+name)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
manifest={'source_commit':commit,'purpose':'Follow-up repair, computation and matched-data Dedupe evidence. Pair IDs, benchmark identity labels, and normalized public listing text in review cache keys are included. Complete source catalogs are downloaded separately. Dedupe settings contain learned vocabulary. Upstream data/model terms apply. Restore v1 first for original model predictions.',
          'files':{p.relative_to(root).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(files)}}
target=root/'artifacts/cataloggraph-evidence-v2.zip'
if target.exists():raise RuntimeError('Refusing to overwrite existing follow-up archive')
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for p in sorted(files):archive.write(p,p.relative_to(root).as_posix())
    archive.writestr('EVIDENCE-V2-MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
with zipfile.ZipFile(target) as archive:
    assert archive.testzip() is None
    for name,entry in manifest['files'].items():assert hashlib.sha256(archive.read(name)).hexdigest()==entry['sha256']
result={'file':target.name,'source_commit':commit,'sha256':sha(target),'bytes':target.stat().st_size,'files':len(files)}
(root/'reports/evidence-release-v2.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps(result))
