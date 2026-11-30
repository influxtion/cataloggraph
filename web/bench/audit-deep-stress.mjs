import {writeFile} from 'node:fs/promises';
import assert from 'node:assert/strict';
import {auditBridges} from '../src/group-audit.js';
import {contentKey,edgeKey} from '../src/review-core.js';
let random=20261129;const next=()=>{random=(Math.imul(random,1664525)+1013904223)>>>0;return random/4294967296;};
const n=5000,records=Array.from({length:n},(_,i)=>({id:String(i),title:'Synthetic listing '+i})),decisions=[],edges=[],scores={};
const make=(a,b)=>({a:String(a),b:String(b),key:edgeKey(String(a),String(b)),content:contentKey(records[a],records[b])});
for(let i=1;i<n;i++){const e=make(i-1,i);decisions.push({...e,action:'match'});scores[e.content]={probability:.9};}
const keys=new Set();while(edges.length<50000){const a=Math.floor(next()*n),b=Math.floor(next()*n);if(a===b)continue;const e=make(a,b);if(keys.has(e.key))continue;keys.add(e.key);scores[e.content]={probability:next()};edges.push(e);}
const reviewed=new Set(decisions.map(d=>d.key));
function verify(bridges){
 assert.equal(bridges.length,n-1);
 for(const d of bridges){const child=Math.max(Number(d.a),Number(d.b));assert.equal(d.relationships,child*(n-child));}
 for(let child=1;child<n;child+=157){
  const crossing=edges.filter(e=>!reviewed.has(e.key)&&Math.min(+e.a,+e.b)<child&&Math.max(+e.a,+e.b)>=child);
  const d=bridges.find(d=>d.key===edgeKey(String(child-1),String(child))),seen=new Set([d.content]);let support=0;
  for(const e of crossing)if(!seen.has(e.content)){seen.add(e.content);support+=Math.max(0,2*scores[e.content].probability-1);}
  const witnesses=crossing.map(e=>({a:e.a,b:e.b,key:e.key,probability:scores[e.content].probability})).sort((a,b)=>a.probability-b.probability||a.key.localeCompare(b.key)).slice(0,3);
  assert.equal(d.support,support);assert.deepEqual(d.witnesses,witnesses);
 }
}
verify(auditBridges(records,decisions,edges,scores));const milliseconds=[];
for(let i=0;i<3;i++){const start=performance.now(),bridges=auditBridges(records,decisions,edges,scores);milliseconds.push(performance.now()-start);verify(bridges);console.log('completed',i+1,milliseconds.at(-1));}
const result={protocol:'Optimized-only deep-chain stress test, one warm-up and three repetitions. 5,000 synthetic nodes and 50,000 candidates. All cut counts and 32 independently enumerated cut supports/witnesses checked each run. No completed reference timing, hence no speedup claim.',node:process.version,records:n,candidates:edges.length,milliseconds,median_ms:[...milliseconds].sort((a,b)=>a-b)[1],process_peak_rss_kib:process.resourceUsage().maxRSS};
await writeFile('../reports/audit-deep-stress.json',JSON.stringify(result,null,2)+'\n');console.log(JSON.stringify(result));
