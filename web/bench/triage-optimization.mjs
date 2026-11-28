// Controlled feature-cache benchmark: both implementations score identical edges.
import {readFile,writeFile} from 'node:fs/promises';
import {candidates} from '../src/review-core.js';
import {rankCheap} from '../src/triage.js';
import {gateScore as legacyScore} from './gate-reference.mjs';
const records=JSON.parse(await readFile('../experiments/browser-scale/records.json','utf8'));
const model=JSON.parse(await readFile('dist/gate.json','utf8'));const results=[];
for(const n of [1000,5000]){
 const rows=records.slice(0,n),edges=candidates(rows),byId=new Map(rows.map(r=>[r.id,r])),runs=[];
 const baseline=()=>edges.map(e=>[e.key,legacyScore(model,[byId.get(e.a),byId.get(e.b)])]);
 for(let repeat=0;repeat<3;repeat++){
  const run={},outputs={};
  for(const [name,fn] of (repeat%2?[['cached',()=>rankCheap(rows,edges,model)],['baseline',baseline]]:[['baseline',baseline],['cached',()=>rankCheap(rows,edges,model)]])){const start=performance.now();outputs[name]=fn();run[name+'_milliseconds']=performance.now()-start;}
  run.max_score_error=Math.max(...outputs.cached.map(([key,p],i)=>{if(key!==outputs.baseline[i][0])throw Error('Pair mismatch');return Math.abs(p-outputs.baseline[i][1]);}));
  if(run.max_score_error!==0)throw Error('Changed ranking scores');runs.push(run);
 }
 const median=key=>runs.map(r=>r[key]).sort((a,b)=>a-b)[1],cached=median('cached_milliseconds'),baselineTime=median('baseline_milliseconds');
 results.push({listings:n,pairs:edges.length,runs,baseline_median_milliseconds:baselineTime,cached_median_milliseconds:cached,speedup:baselineTime/cached});console.log(JSON.stringify(results.at(-1)));
}
await writeFile('../reports/quick-ranking-optimization.json',JSON.stringify({runtime:process.version,selection:'Same rows and candidate pairs as original scale benchmark',includes:['record preparation on every pass','pair features','220-tree scoring'],excludes:['retrieval','rendering','neural inference'],comparison:'Three alternating repetitions; exact score equality required',results},null,2)+'\n');
await writeFile('../reports/quick-ranking-scale.json',JSON.stringify({runtime:process.version,data:'WDC reference listings, same rows as browser-catalog-scale.json',includes:['record preparation on every pass','pair feature construction','220-tree model scoring'],excludes:['retrieval','DOM rendering','neural inference'],results:results.map(r=>({listings:r.listings,pairs:r.pairs,milliseconds:r.runs.map(x=>x.cached_milliseconds),median_milliseconds:r.cached_median_milliseconds}))},null,2)+'\n');
