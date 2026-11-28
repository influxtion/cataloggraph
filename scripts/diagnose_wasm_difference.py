"""Isolate native kernel/graph differences on validation-only token IDs."""
import gc,json
from pathlib import Path
import numpy as np
import onnxruntime as ort
root=Path('experiments/browser-wasm-v2')
wasm=np.array([r['probability'] for r in json.loads((root/'validation.json').read_text())])
native=np.load('artifacts/onnx/accurate-v2/probabilities.npz')['validation']
tokens=json.loads((root/'python-tokens.json').read_text())['validation']
indices=sorted(set(list(range(8))+np.argsort(abs(wasm-native))[-8:].tolist()))
report={'validation_indices':indices,'onnxruntime':ort.__version__,'modes':{}}
for name in ['all','basic','disabled','no_prepack']:
    options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
    if name=='basic':options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    if name=='disabled':options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if name=='no_prepack':options.add_session_config_entry('session.disable_prepacking','1')
    session=ort.InferenceSession('artifacts/onnx/accurate-v2/model-int8-channel.onnx',sess_options=options,providers=['CPUExecutionProvider'])
    result=[]
    for i in indices:
        ids=np.array([tokens[i]],dtype=np.int64)
        z=session.run(None,{'input_ids':ids,'attention_mask':np.ones_like(ids)})[0]
        p=float(1/(1+np.exp(np.clip(z[0,0]-z[0,1],-80,80))))
        result.append({'index':i,'probability':p,'wasm_probability':float(wasm[i]),'error_vs_wasm':abs(p-wasm[i])})
    report['modes'][name]=result;print(name,'max error',max(r['error_vs_wasm'] for r in result),flush=True)
    del session;gc.collect()
Path('reports/wasm-kernel-diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
