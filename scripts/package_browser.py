"""Package versioned public inference assets without training data or secrets."""
import hashlib
import json
import zipfile
from pathlib import Path

root = Path('web/dist')
folder = root/'models/accurate-v2'
manifest = json.loads((folder/'manifest.json').read_text())
for part in manifest['parts']:
    path = folder/part['file']
    assert path.stat().st_size == part['bytes']
    assert hashlib.file_digest(path.open('rb'), 'sha256').hexdigest() == part['sha256']
target = Path('artifacts/browser-models-v0.2.zip')
with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
    for path in sorted(folder.iterdir()):
        archive.write(path, path.relative_to(root).as_posix())
result = {'file': target.name, 'bytes': target.stat().st_size,
          'sha256': hashlib.file_digest(target.open('rb'), 'sha256').hexdigest(),
          'neural_sha256': manifest['sha256']}
Path('reports/browser-release.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result))
