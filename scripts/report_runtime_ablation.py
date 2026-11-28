"""Separate quantization and filtering gains from the complete pipeline comparison."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

r=json.loads(Path('reports/runtime-ablation.json').read_text());m=r['median_seconds']
labels={'pytorch_fp32':'PyTorch FP32 · batch 16','onnx_fp32':'ONNX FP32 · batch 1','onnx_int8':'ONNX INT8 · batch 1','onnx_int8_gate':'ONNX INT8 + gate · batch 1'}
lines=['# Native CPU runtime ablation','',
f"The complete INT8-and-filter pipeline is **{r['combined_speedup']:.2f}× faster** than the original PyTorch FP32 pipeline on the fixed 512-pair sample. Within ONNX Runtime at batch size one, quantization contributes **{r['quantization_speedup_same_backend']:.2f}×**, and adding the filter contributes another **{r['gate_speedup_same_model']:.2f}×**. These factors have different denominators and should not be attributed to quantization alone.",'',
'| Pipeline | Median seconds | Repetition 1 | Repetition 2 | Repetition 3 |','|---|---:|---:|---:|---:|']
for key,label in labels.items():lines.append(f"| {label} | {m[key]:.3f} | "+' | '.join(f"{x[key]['seconds']:.3f}" for x in r['runs'])+' |')
lines+=['','## Protocol','',
'The same 512 test pairs are sampled without replacement with NumPy seed 2026. Models are resident, each method receives an untimed full-sample warm-up, and the four methods alternate forward/reverse execution order across three timed repetitions. PyTorch and ONNX use two CPU threads. Timings include fresh tokenization and, for the gated arm, feature extraction and filtering. They exclude model loading, retrieval, HTTP, rendering and browser downloads. Every run must reproduce its separately evaluated score vector within 0.001 maximum probability error.','',
'The PyTorch-to-ONNX comparison changes both backend and batching. It is a complete-pipeline comparison, not an isolated backend effect. The ONNX FP32/INT8 and INT8/gated comparisons retain the same backend and batch size. The benchmark starts after all nine controlled training and evaluation runs complete; unrelated operating-system work can still occur. Three repetitions characterize this machine and workload, not a universal speedup.','',
'The deployed WebAssembly worker is separately audited on all 4,500 pairs. These native CPU timings are not browser inference or page-load measurements. The earlier timing report was collected under concurrent GPU research load and remains available for provenance; use this four-arm report for the final headline.','',
'```sh','python scripts/benchmark_runtime_ablation.py','python scripts/report_runtime_ablation.py','```','',
'[Raw runs, model hashes and software versions](runtime-ablation.json) · [Browser accuracy audit](browser-wasm-v2.json) · [Earlier timing](browser-runtime.json)','']
Path('reports/runtime-study.md').write_text('\n'.join(lines),encoding='utf-8')
fig,ax=plt.subplots(figsize=(9,4.8));fig.patch.set_facecolor('#f6f8f7');ax.set_facecolor('#f6f8f7')
bars=ax.barh(list(labels.values())[::-1],[m[k] for k in reversed(labels)],color=['#137451','#4d947c','#819e95','#a4ada9'])
for bar in bars:ax.text(bar.get_width()+max(m.values())*.015,bar.get_y()+bar.get_height()/2,f'{bar.get_width():.2f} s',va='center',fontsize=10)
ax.set_xlim(0,max(m.values())*1.19);ax.set_xlabel('Seconds for 512 pairs · median of three runs');ax.spines[['top','right','left']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
ax.set_title('Where the inference speedup comes from',loc='left',fontweight='bold',pad=20)
fig.text(.04,.025,'Native CPU, two threads, resident models, alternating execution order; fresh tokenization and features included.\nQuantization and gating use matched ONNX batch sizes. The PyTorch comparison also changes batching. Not browser latency.',fontsize=8,color='#53675e')
fig.tight_layout(rect=[0,.12,1,1])
for ext in ['png','svg']:fig.savefig(Path('reports/figures')/f'runtime-ablation.{ext}',dpi=170,facecolor=fig.get_facecolor())
print('Rendered four-arm runtime comparison.')
