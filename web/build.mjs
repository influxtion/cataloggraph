import {build} from 'esbuild';
import {mkdir,copyFile,access,writeFile} from 'node:fs/promises';
await build({entryPoints:['src/inference-worker.js'],bundle:true,format:'esm',platform:'browser',outfile:'dist/inference-worker.js',minify:true});
await mkdir('dist/runtime',{recursive:true});
for(const file of ['ort-wasm-simd-threaded.wasm','ort-wasm-simd-threaded.mjs']) await copyFile('node_modules/onnxruntime-web/dist/'+file,'dist/runtime/'+file);
await copyFile('src/review-core.js','dist/review-core.js');
await copyFile('src/code-bridges.js','dist/code-bridges.js');
await copyFile('src/review-policy.js','dist/review-policy.js');
await copyFile('src/group-audit.js','dist/group-audit.js');
await copyFile('src/audit-paths.js','dist/audit-paths.js');
await copyFile('src/audit-challenges-v3.js','dist/audit-challenges-v3.js');
await copyFile('src/repair-policy.js','dist/repair-policy.js');
await copyFile('src/veto-audit.js','dist/veto-audit.js');
await copyFile('src/audit-worker.js','dist/audit-worker.js');
await copyFile('src/gate.js','dist/gate.js');
await copyFile('src/triage.js','dist/triage.js');
await copyFile('src/triage-worker.js','dist/triage-worker.js');
await mkdir('dist/evidence-data',{recursive:true});
for(const name of ['unseen-test','portable-classifier','browser-wasm-v2','transfer-review','browser-runtime','quick-ranking-scale','transfer-connectivity','progressive-review','impact-refinement','expanded-adaptive','repair-study','queue-optimization','audit-optimization','dedupe-comparison'])await copyFile('../reports/'+name+'.json','dist/evidence-data/'+name+'.json');
let controlledAvailable=false,runtimeAvailable=false,correlatedAvailable=false,vetoAvailable=false;
try{await access('../reports/controlled-neural.json');await copyFile('../reports/controlled-neural.json','dist/evidence-data/controlled-neural.json');controlledAvailable=true;}catch{}
try{await access('../reports/runtime-ablation.json');await copyFile('../reports/runtime-ablation.json','dist/evidence-data/runtime-ablation.json');runtimeAvailable=true;}catch{}
try{await access('../reports/repair-correlated-study.json');await copyFile('../reports/repair-correlated-study.json','dist/evidence-data/repair-correlated-study.json');correlatedAvailable=true;}catch{}
try{await access('../reports/repair-veto-study.json');await copyFile('../reports/repair-veto-study.json','dist/evidence-data/repair-veto-study.json');vetoAvailable=true;}catch{}
await writeFile('dist/evidence-data/manifest.json',JSON.stringify({controlledAvailable,runtimeAvailable,correlatedAvailable,vetoAvailable}));
console.log('Built browser inference worker, runtime and review core.');
