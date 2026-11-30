import {readFile,writeFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
import {groups,contentKey,edgeKey} from '../src/review-core.js';
import {groups as reference} from './group-reference.mjs';
const read=async p=>JSON.parse(await readFile(p,'utf8')),results=[];
function measure(name,records,decisions){
 const expected=reference(records,decisions);assert.deepEqual(groups(records,decisions),expected);
 const times={reference:[],optimized:[]};
 for(let i=0;i<3;i++)for(const method of i%2?['optimized','reference']:['reference','optimized']){const start=performance.now(),actual=(method==='reference'?reference:groups)(records,decisions);times[method].push(performance.now()-start);assert.deepEqual(actual,expected);}
 const median=a=>[...a].sort((a,b)=>a-b)[1];
 const result={name,records:records.length,decisions:decisions.length,groups:expected.length,times,reference_ms:median(times.reference),optimized_ms:median(times.optimized),speedup:median(times.reference)/median(times.optimized),exact_partition:true};results.push(result);console.log(JSON.stringify(result));
}
for(const category of ['camera','notebook']){const records=await read(`../experiments/transfer-catalogs/${category}.json`);for(const seed of [101,103,107]){const state=await read(`../experiments/repair-v1/development/${category}-0.03-${seed}.json`);measure(`${category}-${seed}`,records,state.decisions);}}
for(const n of [1000,5000]){
 const records=Array.from({length:n},(_,i)=>({id:String(i),title:'Synthetic '+i})),decisions=[];
 function add(a,b,action){decisions.push({a:String(a),b:String(b),key:edgeKey(String(a),String(b)),content:contentKey(records[a],records[b]),action});}
 for(let i=1;i<n;i++)if(i%100)add(i,i-1,'match');
 for(let i=0;i<n-100;i++)add(i,i+100,'different');
 measure(`synthetic-${n}`,records,decisions);
}
await writeFile('../reports/group-optimization.json',JSON.stringify({protocol:'Frozen per-merge negative scan versus union-by-size/path-compression then final negative validation; same process, one warm-up each, three alternating repeats; exact partitions verified. Six real development graphs and two explicit synthetic stress graphs. Excludes inference, ranking and rendering.',node:process.version,results},null,2)+'\n');
