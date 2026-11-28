# Native CPU runtime ablation

The complete INT8-and-filter pipeline is **8.30× faster** than the original PyTorch FP32 pipeline on the fixed 512-pair sample. Within ONNX Runtime at batch size one, quantization contributes **2.60×**, and adding the filter contributes another **2.46×**. These factors have different denominators and should not be attributed to quantization alone.

| Pipeline | Median seconds | Repetition 1 | Repetition 2 | Repetition 3 |
|---|---:|---:|---:|---:|
| PyTorch FP32 · batch 16 | 68.009 | 72.403 | 67.326 | 68.009 |
| ONNX FP32 · batch 1 | 52.489 | 53.435 | 52.489 | 51.703 |
| ONNX INT8 · batch 1 | 20.163 | 20.566 | 20.142 | 20.163 |
| ONNX INT8 + gate · batch 1 | 8.194 | 8.352 | 8.194 | 8.167 |

## Protocol

The same 512 test pairs are sampled without replacement with NumPy seed 2026. Models are resident, each method receives an untimed full-sample warm-up, and the four methods alternate forward/reverse execution order across three timed repetitions. PyTorch and ONNX use two CPU threads. Timings include fresh tokenization and, for the gated arm, feature extraction and filtering. They exclude model loading, retrieval, HTTP, rendering and browser downloads. Every run must reproduce its separately evaluated score vector within 0.001 maximum probability error.

The PyTorch-to-ONNX comparison changes both backend and batching. It is a complete-pipeline comparison, not an isolated backend effect. The ONNX FP32/INT8 and INT8/gated comparisons retain the same backend and batch size. The benchmark starts after all nine controlled training and evaluation runs complete; unrelated operating-system work can still occur. Three repetitions characterize this machine and workload, not a universal speedup.

The deployed WebAssembly worker is separately audited on all 4,500 pairs. These native CPU timings are not browser inference or page-load measurements. The earlier timing report was collected under concurrent GPU research load and remains available for provenance; use this four-arm report for the final headline.

```sh
python scripts/benchmark_runtime_ablation.py
python scripts/report_runtime_ablation.py
```

[Raw runs, model hashes and software versions](runtime-ablation.json) · [Browser accuracy audit](browser-wasm-v2.json) · [Earlier timing](browser-runtime.json)
