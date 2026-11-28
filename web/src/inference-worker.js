import {RobertaTokenizer, env} from '@huggingface/transformers';
import * as ort from 'onnxruntime-web/wasm';
import {pairTokenIds} from './model-input.js';

let session, tokenizer, manifest;
const variant=new URL(self.location.href).searchParams.get('model')||'accurate-v2';
if(!['accurate-v2','accurate-v3'].includes(variant))throw new Error('Unknown model variant');
const base = new URL(`./models/${variant}/`, self.location.href);
env.allowRemoteModels = false;
env.allowLocalModels = true;
env.localModelPath = new URL('./models/', self.location.href).href;
ort.env.wasm.wasmPaths = new URL('./runtime/',self.location.href).href;
ort.env.wasm.numThreads = 1;
const hex = bytes => [...new Uint8Array(bytes)].map(x=>x.toString(16).padStart(2,'0')).join('');
async function cached(url) {
  let cache, response;
  try { cache = await caches.open('cataloggraph-model-v1'); response = await cache.match(url); } catch {}
  if (!response) {
    response = await fetch(url);
    if(!response.ok) throw new Error(`Model download failed (${response.status}).`);
    // Restricted browsers or full disks can deny caching without denying inference.
    if(cache) { try { await cache.put(url,response.clone()); } catch {} }
  }
  return response;
}
async function load(id) {
  if (session) return manifest;
  const response = await fetch(new URL('manifest.json',base));
  if(!response.ok) throw new Error('Model manifest is unavailable.');
  manifest = await response.json();
  const weights = new Uint8Array(manifest.bytes);
  let offset = 0;
  for(const part of manifest.parts) {
    const bytes = await (await cached(new URL(part.file,base))).arrayBuffer();
    if(bytes.byteLength!==part.bytes || hex(await crypto.subtle.digest('SHA-256',bytes))!==part.sha256) throw new Error('Model download failed its integrity check. Clear model cache and retry.');
    weights.set(new Uint8Array(bytes),offset); offset+=bytes.byteLength;
    postMessage({id,progress:`Loading model · ${Math.round(offset/manifest.bytes*100)}%`});
  }
  const [tokenizerJSON, tokenizerConfig] = await Promise.all(['tokenizer.json','tokenizer_config.json'].map(async file => {
    const r=await fetch(new URL(file,base)); if(!r.ok) throw new Error('Tokenizer file unavailable: '+file); return r.json();
  }));
  tokenizer = new RobertaTokenizer(tokenizerJSON,tokenizerConfig);
  postMessage({id,progress:'Preparing local inference…'});
  session = await ort.InferenceSession.create(weights, {executionProviders:['wasm'], graphOptimizationLevel:'all'});
  return manifest;
}
async function score(pairs) {
  // Dynamic quantization scales depend on batch contents. Score one pair at a
  // time so the same content has the same score regardless of review order.
  if(pairs.length>1) { const result=[];for(const p of pairs)result.push(...await score([p]));return result; }
  const ids=pairTokenIds(tokenizer,pairs[0],manifest.max_length);
  const feeds={input_ids:new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,ids.length]),attention_mask:new ort.Tensor('int64',new BigInt64Array(ids.length).fill(1n),[1,ids.length])};
  const output=await session.run(feeds);
  const logits=output.logits.data;
  return pairs.map((_,i)=>1/(1+Math.exp(logits[2*i]-logits[2*i+1])));
}
self.onmessage=async ({data})=>{
  try {
    if(data.type==='load') postMessage({id:data.id,result:await load(data.id)});
    else if(data.type==='score') { await load(data.id); const start=performance.now(); postMessage({id:data.id,result:{probabilities:await score(data.pairs),milliseconds:performance.now()-start,model:manifest.sha256}}); }
    else if(data.type==='clear-cache') { await caches.delete('cataloggraph-model-v1'); postMessage({id:data.id,result:true}); }
  } catch(error) { postMessage({id:data.id,error:error.message}); }
};
