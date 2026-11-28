import {readFile,writeFile} from 'node:fs/promises';
import {codeBridges} from '../src/code-bridges.js';
for(const category of ['camera','notebook']){
 const records=JSON.parse(await readFile(`../experiments/transfer-catalogs/${category}.json`,'utf8'));
 const original=JSON.parse(await readFile(`../experiments/transfer-catalogs/${category}-candidates.json`,'utf8'));
 const start=performance.now(),edges=codeBridges(records,original.edges);
 await writeFile(`../experiments/transfer-catalogs/${category}-bridges-candidates.json`,JSON.stringify({milliseconds:original.milliseconds+performance.now()-start,k:12,bridge:{anchors:3,maxPosting:512},edges}));
 console.log(category,original.edges.length,edges.length);
}
