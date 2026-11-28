"""Package the exact native inference models, without source datasets or credentials."""
import json
import zipfile
from pathlib import Path
from cataloggraph.data import sha256,write_json

root=Path(__file__).resolve().parents[1]
files=list((root/'models/unseen-roberta/cross').glob('*'))
files += [root/name for name in ['experiments/portable-gate.joblib','artifacts/onnx/accurate-v3/model.onnx',
    'artifacts/onnx/accurate-v2/model-int8-channel.onnx','artifacts/onnx/accurate-v2/probabilities.npz',
    'LICENSE','web/dist/licenses/roberta-fairseq-MIT.txt','web/dist/licenses/onnxruntime-MIT.txt']]
files=sorted(files)
assert all(p.is_file() for p in files)
manifest={'purpose':'Restore the exact models used by the native runtime and transfer experiments at a source checkout root.',
    'scope':'Original browser-v0.2 source model, its FP32/INT8 ONNX graphs, portable gate and native reference probabilities. Controlled nine-run research checkpoints are a separate release.',
    'files':{p.relative_to(root).as_posix():{'bytes':p.stat().st_size,'sha256':sha256(p)} for p in files}}
target=root/'artifacts/cataloggraph-inference-v1.zip'
with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in files:z.write(p,p.relative_to(root).as_posix())
    z.writestr('INFERENCE-MANIFEST.json',json.dumps(manifest,indent=2)+'\n')
result={'file':target.name,'bytes':target.stat().st_size,'sha256':sha256(target),'files':len(files),
    'url':'https://github.com/influxtion/cataloggraph/releases/download/inference-v1/'+target.name}
write_json(root/'reports/inference-release.json',result);print(json.dumps(result))
