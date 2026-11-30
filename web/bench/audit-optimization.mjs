import {readFile,writeFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
import {auditBridges,rankAudits} from '../src/group-audit.js';
import {auditBridges as reference} from './group-audit-reference.mjs';
import {edgeKey,contentKey} from '../src/review-core.js';
import {rankCheap} from '../src/triage.js';
const read=async p=>JSON.parse(await readFile(p,'utf8')),results=[];
function verify(a,b){assert.equal(a.length,b.length);const lookup=new Map(b.map(d=>[d.key,d]));let error=0;
 for(const d of a){const r=lookup.get(d.key);assert.equal(d.relationships,r.relationships);assert.deepEqual(d.witnesses,r.witnesses);error=Math.max(error,Math.abs(d.support-r.support));}assert(error<1e-8);assert.deepEqual(rankAudits(a,'support-risk').map(d=>d.key),rankAudits(b,'support-risk').map(d=>d.key));return error;
}
function measure(name,records,decisions,edges,scores,fast){
 const args=[records,decisions,edges,scores,fast],expected=reference(...args),warm=auditBridges(...args),error=verify(warm,expected),times={reference:[],optimized:[]};
 for(let repeat=0;repeat<3;repeat++)for(const method of repeat%2?['optimized','reference']:['reference','optimized']){const start=performance.now(),value=(method==='reference'?reference:auditBridges)(...args),ms=performance.now()-start;verify(value,expected);times[method].push(ms);}
 const median=v=>[...v].sort((a,b)=>a-b)[1],result={name,records:records.length,edges:edges.length,bridges:expected.length,times,reference_ms:median(times.reference),optimized_ms:median(times.optimized),speedup:median(times.reference)/median(times.optimized),max_support_error:error,exact_witnesses_and_ranking:true};results.push(result);console.log(JSON.stringify(result));
}
const model=await read('dist/gate.json');
for(const category of ['camera','notebook']){
 const records=await read(`../experiments/transfer-catalogs/${category}.json`),byId=new Map(records.map(r=>[r.id,r])),raw=(await read(`../experiments/transfer-catalogs/${category}-candidates.json`)).edges,cheap=new Map(rankCheap(records,raw,model)),edges=raw.map(e=>({...e,content:contentKey(byId.get(e.a),byId.get(e.b))})),fast=Object.fromEntries(edges.map(e=>[e.content,cheap.get(e.key)]));
 for(const seed of [101,103,107]){const s=await read(`../experiments/repair-v1/development/${category}-0.03-${seed}.json`);measure(`${category}-${seed}`,records,s.decisions,edges,s.scores,fast);}
}
for(const shape of ['chain','balanced','star']){
 let random=20261129;const next=()=>{random=(Math.imul(random,1664525)+1013904223)>>>0;return random/4294967296;};
 const n=shape==='chain'?1000:5000,candidateCount=shape==='chain'?10000:50000,records=Array.from({length:n},(_,i)=>({id:String(i),title:'Synthetic listing '+i})),decisions=[],edges=[],scores={};
 const edge=(a,b)=>({a:String(a),b:String(b),key:edgeKey(String(a),String(b)),content:contentKey(records[a],records[b])});
 for(let i=1;i<n;i++){const p=shape==='chain'?i-1:shape==='star'?0:Math.floor((i-1)/2),e=edge(p,i);decisions.push({...e,action:'match'});scores[e.content]={probability:.9};}
 const keys=new Set();while(edges.length<candidateCount){const a=Math.floor(next()*n),b=Math.floor(next()*n);if(a===b)continue;const e=edge(a,b);if(keys.has(e.key))continue;keys.add(e.key);scores[e.content]={probability:next()};edges.push(e);}
 measure('synthetic-'+shape,records,decisions,edges,scores,{});
}
await writeFile('../reports/audit-optimization.json',JSON.stringify({protocol:'Same-process direct-path versus heavy-light aggregation. One full warm-up each, three alternating timed repetitions. Six real development snapshots and three explicitly synthetic tree shapes: chain 1,000 nodes/10,000 candidates; balanced and star 5,000/50,000. The earlier 5,000/50,000 chain reference run was stopped after more than 6 minutes without completing the first warm-up; no speedup is inferred from that incomplete run. No neural inference or UI rendering included. Exact split counts, top-three witnesses and complete support-risk ranking checked every run.',node:process.version,results},null,2)+'\n');
