import {build} from 'esbuild';
import {mkdir,copyFile} from 'node:fs/promises';
await build({entryPoints:['src/inference-worker.js'],bundle:true,format:'esm',platform:'browser',outfile:'dist/inference-worker.js',minify:true});
await mkdir('dist/runtime',{recursive:true});
for(const file of ['ort-wasm-simd-threaded.wasm','ort-wasm-simd-threaded.mjs']) await copyFile('node_modules/onnxruntime-web/dist/'+file,'dist/runtime/'+file);
await copyFile('src/review-core.js','dist/review-core.js');
await copyFile('src/gate.js','dist/gate.js');
console.log('Built browser inference worker, runtime and review core.');
