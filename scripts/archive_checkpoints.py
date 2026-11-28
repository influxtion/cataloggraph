"""Publish verified completed checkpoints and reclaim local disk space.

Only this experiment's completed model files are removed, after the remote
asset's SHA-256 and size match. Evaluation restores one model at a time.
"""
import hashlib,json,os,shutil,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO='influxtion/cataloggraph';TAG='controlled-checkpoints-v1'
def gh(*args):return subprocess.check_output(['gh',*args],text=True).strip()
trials=[(ROOT/'experiments'/('identifier-v1' if arm=='identifier' else 'controlled-v1')/f'{arm}-{seed}') for arm in ['roberta','ditto','identifier'] for seed in [17,41,73]]
while True:
    for folder in trials:
        if not (folder/'complete.json').exists() or (folder/'remote.json').exists():continue
        source=(folder/'model.pt').resolve()
        assert source.is_relative_to(ROOT/'experiments') and source.name=='model.pt'
        expected=json.loads((folder/'complete.json').read_text())['checkpoint_sha256']
        assert hashlib.file_digest(source.open('rb'),'sha256').hexdigest()==expected
        alias=ROOT/'artifacts'/'checkpoint-uploads'/(folder.name+'.pt');alias.parent.mkdir(parents=True,exist_ok=True)
        if not alias.exists():os.link(source,alias)
        release=json.loads(gh('api',f'repos/{REPO}/releases/tags/{TAG}'))
        asset=next((a for a in release['assets'] if a['name']==alias.name),None)
        if asset is None:
            print('Uploading '+alias.name,flush=True)
            subprocess.run(['gh','release','upload',TAG,str(alias),'--repo',REPO],check=True)
            release=json.loads(gh('api',f'repos/{REPO}/releases/tags/{TAG}'))
            asset=next(a for a in release['assets'] if a['name']==alias.name)
        if asset.get('digest')!='sha256:'+expected or asset['size']!=source.stat().st_size:
            raise RuntimeError('Remote checkpoint integrity not established; retaining local model')
        (folder/'remote.json').write_text(json.dumps({'url':asset['browser_download_url'],'sha256':expected,'bytes':asset['size']},indent=2)+'\n')
        alias.unlink()
        # Keep a working copy when space allows, avoiding another download for
        # the imminent paired evaluation. The evaluator releases it afterward.
        if shutil.disk_usage(ROOT).free < 6*1024**3:source.unlink()
        print('Verified and archived '+folder.name,flush=True)
        published={p.name:json.loads((p/'remote.json').read_text()) for p in trials if (p/'remote.json').exists()}
        (ROOT/'reports'/'controlled-artifacts.json').write_text(json.dumps(published,indent=2)+'\n')
    if all((folder/'remote.json').exists() for folder in trials):break
    time.sleep(15)
