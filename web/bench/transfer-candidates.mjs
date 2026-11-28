import {readFile,writeFile} from 'node:fs/promises';
import {candidates} from '../src/review-core.js';
for(const category of ['camera','notebook']){
 const rows=JSON.parse(await readFile(`../experiments/transfer-catalogs/${category}.json`,'utf8'));
 const start=performance.now(),edges=candidates(rows,12);
 await writeFile(`../experiments/transfer-catalogs/${category}-candidates.json`,JSON.stringify({milliseconds:performance.now()-start,k:12,edges}));
 console.log(category,rows.length,edges.length);
}
