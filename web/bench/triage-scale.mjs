import {readFile,writeFile} from 'node:fs/promises';
import {candidates} from '../src/review-core.js';
import {rankCheap} from '../src/triage.js';
const records=JSON.parse(await readFile('../experiments/browser-scale/records.json','utf8'));
const model=JSON.parse(await readFile('dist/gate.json','utf8'));const results=[];
for(const n of [1000,5000]){
 const rows=records.slice(0,n),edges=candidates(rows),runs=[];
 for(let repeat=0;repeat<3;repeat++){const start=performance.now();const scores=rankCheap(rows,edges,model);runs.push(performance.now()-start);if(scores.length!==edges.length)throw Error('Incomplete triage');}
 results.push({listings:n,pairs:edges.length,milliseconds:runs,median_milliseconds:[...runs].sort((a,b)=>a-b)[1]});console.log(JSON.stringify(results.at(-1)));
}
await writeFile('../reports/quick-ranking-scale.json',JSON.stringify({runtime:process.version,data:'WDC reference listings, same rows as browser-catalog-scale.json',includes:['feature construction','220-tree model scoring'],excludes:['retrieval','DOM rendering','neural inference'],results},null,2)+'\n');
