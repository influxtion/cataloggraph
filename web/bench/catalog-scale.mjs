import {readFile,writeFile} from 'node:fs/promises';
import {candidates,contentKey} from '../src/review-core.js';
const records=JSON.parse(await readFile('../experiments/browser-scale/records.json','utf8'));
const results=[];
for(const n of [1000,2500,5000]){
 const rows=records.slice(0,n),byId=new Map(rows.map(r=>[r.id,r]));const runs=[];
 for(let repeat=0;repeat<3;repeat++){
  global.gc?.();const before=process.memoryUsage().heapUsed;const start=performance.now();
  const edges=candidates(rows).map(e=>({...e,content:contentKey(byId.get(e.a),byId.get(e.b))}));
  runs.push({milliseconds:performance.now()-start,candidates:edges.length,heap_delta_bytes:process.memoryUsage().heapUsed-before});
 }
 results.push({listings:n,possible_pairs:n*(n-1)/2,runs,median_milliseconds:runs.map(r=>r.milliseconds).sort((a,b)=>a-b)[1]});
 console.log(JSON.stringify(results.at(-1)));
}
await writeFile('../reports/browser-catalog-scale.json',JSON.stringify({data:'First 5000 WDC Block tableB reference listings in archive order',runtime:process.version,platform:process.platform,includes:['sparse BM25 candidate generation','pair content cache keys'],excludes:['CSV parsing','DOM rendering','model scoring'],results},null,2)+'\n');
