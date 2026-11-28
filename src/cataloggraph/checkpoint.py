"""Restore a published experimental checkpoint with content verification."""
import hashlib,json
from pathlib import Path
from urllib.request import urlopen

def restore(folder):
    folder=Path(folder);path=folder/'model.pt'
    expected=json.loads((folder/'complete.json').read_text())['checkpoint_sha256']
    if not path.exists():
        remote=json.loads((folder/'remote.json').read_text())
        if remote['sha256']!=expected:raise ValueError('Checkpoint manifests disagree')
        temporary=folder/'model.download'
        with urlopen(remote['url'],timeout=120) as response,temporary.open('wb') as stream:
            while chunk:=response.read(1024*1024):stream.write(chunk)
        if hashlib.file_digest(temporary.open('rb'),'sha256').hexdigest()!=expected:
            temporary.unlink();raise ValueError('Downloaded checkpoint checksum mismatch')
        temporary.replace(path)
    elif hashlib.file_digest(path.open('rb'),'sha256').hexdigest()!=expected:
        raise ValueError('Checkpoint checksum mismatch')
    return path
