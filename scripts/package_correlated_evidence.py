"""Create immutable v3 evidence only after all correlated trials are complete."""
import hashlib,json,subprocess,zipfile
from pathlib import Path

root=Path(__file__).resolve().parents[1]
read=lambda p:json.loads((root/p).read_text(encoding='utf8'))
protocol=read('reports/repair-correlated-protocol-v4.json')
for category in protocol['evaluation']['categories']:
    report=read(f'reports/repair-correlated-v4-evaluation-{category}.json')
    assert len(report['trials'])==60 and all(len(t['methods'])==50 for t in report['trials'])
    stress=read(f'reports/repair-identity-stress-{category}.json')
    assert len(stress['trials'])==5 and all(len(t['methods'])==2 for t in stress['trials'])
assert (root/'reports/repair-correlated-study.json').exists()
files=set()
for pattern in ['repair-correlated*.json','repair-monitor*.json','correlated-repair*.json','repair-identity-stress*.json','repair-anchor*.json']:
    files.update((root/'reports').glob(pattern))
for folder in ['repair-correlated','repair-correlated-v2','repair-correlated-v3','repair-correlated-v4','repair-identity-stress','repair-anchor','repair-anchor-v2']:
    files.update((root/'experiments'/folder).rglob('*.json'))
files.add(root/'experiments/transfer-catalogs/monitor-native-scores.json')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
manifest={'source_commit':commit,'selection_commit':'b701d8a262b98bd3348ebc4fd4cd8238fa11d862',
          'purpose':'Correlated-review development iterations and all final traces, including all baseline outcomes. Contains public benchmark IDs, identity labels, source names, normalized listing text in content keys, and native monitor score cache. Upstream data/model terms apply. No model weights or credentials. Prior evidence releases are unchanged.',
          'files':{p.relative_to(root).as_posix():{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(files)}}
target=root/'artifacts/cataloggraph-evidence-v3.zip'
if target.exists():raise FileExistsError('Refusing to overwrite immutable evidence')
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(files):z.write(p,p.relative_to(root).as_posix())
    z.writestr('EVIDENCE-V3-MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
with zipfile.ZipFile(target) as z:
    assert z.testzip() is None
    for name,entry in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==entry['sha256']
result={'file':target.name,'source_commit':commit,'sha256':sha(target),'bytes':target.stat().st_size,'files':len(files)}
(root/'reports/evidence-release-v3.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps(result))
