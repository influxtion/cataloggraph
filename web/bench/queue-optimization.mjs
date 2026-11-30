import {readFile,writeFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
import * as before from './review-policy-reference.mjs';
import * as after from '../src/review-policy.js';
import {contentKey} from '../src/review-core.js';
import {rankCheap} from '../src/triage.js';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const model=await read('dist/gate.json'),manifest=await read('dist/models/accurate-v2/manifest.json'),results=[];
for(const category of ['camera','notebook']){
 const records=await read(`../experiments/transfer-catalogs/${category}.json`),byId=new Map(records.map(r=>[r.id,r]));
 const raw=(await read(`../experiments/transfer-catalogs/${category}-candidates.json`)).edges,cheap=new Map(rankCheap(records,raw,model)),edges=raw.map(e=>({...e,content:contentKey(byId.get(e.a),byId.get(e.b))})),fast=Object.fromEntries(edges.map(e=>[e.content,cheap.get(e.key)]));
 for(const seed of [101,103,107]){
  const state=await read(`../experiments/repair-v1/development/${category}-0.03-${seed}.json`);
  for(const mode of ['score','coverage','query']){
   const run=implementation=>mode==='query'?implementation.rankRefinementQueue(records,state.decisions,edges,state.scores,fast,model.threshold):implementation.rankReviewQueue(records,state.decisions,edges,state.scores,fast,manifest.threshold,mode);
   const expected=run(before).map(e=>e.key);assert.deepEqual(run(after).map(e=>e.key),expected);
   const times={before:[],after:[]};for(let repeat=0;repeat<3;repeat++)for(const name of repeat%2?['after','before']:['before','after']){const start=performance.now(),value=run(name==='before'?before:after),ms=performance.now()-start;assert.deepEqual(value.map(e=>e.key),expected);times[name].push(ms);}
   const median=x=>[...x].sort((a,b)=>a-b)[1];results.push({category,seed,mode,candidates:edges.length,queue_length:expected.length,times,before_ms:median(times.before),after_ms:median(times.after),speedup:median(times.before)/median(times.after),exact_order:true});
  }
 }
}
const output={protocol:'Published e9704c2 queue versus feature-decorated sorting and shared partition; same process, one warm-up each, three alternating repetitions. Six fixed 512-review development snapshots, three queue modes; model inference, CSV import and rendering excluded.',node:process.version,results};await writeFile('../reports/queue-optimization.json',JSON.stringify(output,null,2)+'\n');console.log(JSON.stringify({comparisons:results.length,min_speedup:Math.min(...results.map(r=>r.speedup)),max_speedup:Math.max(...results.map(r=>r.speedup))}));
