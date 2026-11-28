"""Publish small numerical evidence separately from large trained checkpoints."""
import hashlib,json,zipfile
from pathlib import Path
from cataloggraph.data import write_json,sha256

root=Path(__file__).resolve().parents[1]
trials=[root/'experiments'/('identifier-v1' if arm=='identifier' else 'controlled-v1')/f'{arm}-{seed}' for arm in ['roberta','ditto','identifier'] for seed in [17,41,73]]
for trial in trials:
    if not (trial/'complete.json').exists() or not (trial/'remote.json').exists():raise RuntimeError('Trial not completed and archived: '+trial.name)
training={p.name:{'selection':json.loads((p/'selection.json').read_text()),'history':json.loads((p/'history.json').read_text()),'complete':json.loads((p/'complete.json').read_text())} for p in trials}
remote={p.name:json.loads((p/'remote.json').read_text()) for p in trials}
write_json(root/'reports/controlled-training.json',training);write_json(root/'reports/controlled-artifacts.json',remote)
required=['reports/controlled-neural.json','reports/runtime-ablation.json','reports/browser-wasm-v2.json']
for name in required:
    if not (root/name).exists():raise RuntimeError('Required final report missing: '+name)
files=set(root.joinpath('reports').glob('*.json'))
files.discard(root/'reports/evidence-release.json')
files.update(root.joinpath('experiments/transfer-catalogs').glob('*protocol*.json'))
files.update(root.joinpath('experiments/transfer-catalogs').glob('*native-scores.json'))
files.update(root.joinpath('experiments/portable-classifier-v1').glob('*.json'))
files.update(root.joinpath('experiments/controlled-evaluation').glob('*.npy'))
files.update(root.joinpath('experiments/controlled-evaluation').glob('*.json'))
for p in trials:files.update(p/name for name in ['valid.npy','selection.json','history.json','complete.json','remote.json'])
for name in ['experiments/controlled-v1/protocol.json','experiments/identifier-v1/protocol.json','data/cache/predictions/unseen.npz',
             'experiments/portable-cascade-v1/predictions.npz','experiments/portable-valid.npy','experiments/browser-deployment-v1/selection.json',
             'experiments/transfer-catalogs/protocol.json','experiments/transfer-catalogs/protocol-bridges.json']:
    if (root/name).exists():files.add(root/name)
for variant in ['v2','v3']:
    for split in ['validation','test']:
        p=root/f'experiments/browser-wasm-{variant}/{split}.json'
        if p.exists():files.add(p)
for category in ['camera','notebook']:
    for suffix in ['', '-bridges']:
        for ending in ['-candidates.json','-scores.npy']:
            p=root/f'experiments/transfer-catalogs/{category}{suffix}{ending}'
            if p.exists():files.add(p)
files=sorted(files)
manifest={'purpose':'Recompute and inspect public benchmark results without retraining; raw source datasets retain their own terms and are downloaded separately.',
          'files':{p.relative_to(root).as_posix():{'sha256':sha256(p),'bytes':p.stat().st_size} for p in files}}
target=root/'artifacts/cataloggraph-evidence-v1.zip'
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as archive:
    for p in files:archive.write(p,p.relative_to(root).as_posix())
    archive.writestr('EVIDENCE-MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
result={'file':target.name,'sha256':sha256(target),'bytes':target.stat().st_size,'files':len(files)}
write_json(root/'reports/evidence-release.json',result);print(json.dumps(result))
