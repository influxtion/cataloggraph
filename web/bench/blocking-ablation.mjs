// Exploratory coverage ablation after observing the original transfer results.
// All variants and bridge settings are declared before this experiment runs.
import {readFile,writeFile} from 'node:fs/promises';
import {candidates} from '../src/review-core.js';
import {codeBridges} from '../src/code-bridges.js';
import {rankCheap} from '../src/triage.js';
const model=JSON.parse(await readFile('dist/gate.json','utf8'));
const protocol={status:'Exploratory follow-up on previously observed ALASKA categories; not an independent test.',variants:['bm25-k12','bm25-k24','bm25-k48','k12-code-bridges'],bridge:{anchors:3,maxPosting:512,minTokenLength:3,anchorSelection:'First stable ID from up to three distinct sources; fill from stable IDs'},ranker:'Frozen WDC fast classifier',budgets:[64,128,256,512]};
const output={protocol,categories:{}};
for(const category of ['camera','notebook']){
 const records=JSON.parse(await readFile(`../experiments/transfer-catalogs/${category}.json`,'utf8'));const byId=new Map(records.map(r=>[r.id,r]));
 const gold=new Map();for(const r of records)gold.set(r.entity_id,(gold.get(r.entity_id)||0)+1);
 const total=[...gold.values()].reduce((a,n)=>a+n*(n-1)/2,0),variants={};let base;
 for(const name of protocol.variants){
  const start=performance.now();const edges=name==='k12-code-bridges'?codeBridges(records,base,protocol.bridge):candidates(records,Number(name.split('k')[1]));if(name==='bm25-k12')base=edges;
  const candidateMs=performance.now()-start,scoringStart=performance.now(),scores=new Map(rankCheap(records,edges,model)),scoringMs=performance.now()-scoringStart;
  const parent=new Map(records.map(r=>[r.id,r.id])),size=new Map(records.map(r=>[r.id,1]));
  const find=x=>{while(parent.get(x)!==x){parent.set(x,parent.get(parent.get(x)));x=parent.get(x);}return x;};
  const merge=(a,b)=>{a=find(a);b=find(b);if(a===b)return 0;const gained=size.get(a)*size.get(b);parent.set(b,a);size.set(a,size.get(a)+size.get(b));return gained;};
  const positive=e=>byId.get(e.a).entity_id===byId.get(e.b).entity_id;let direct=0;
  for(const e of edges)if(positive(e)){direct++;merge(e.a,e.b);}
  const oracle=[...size].filter(([id])=>find(id)===id).reduce((a,[,n])=>a+n*(n-1)/2,0);
  for(const r of records){parent.set(r.id,r.id);size.set(r.id,1);}
  const ordered=[...edges].sort((a,b)=>scores.get(b.key)-scores.get(a.key)||b.retrieval-a.retrieval||a.key.localeCompare(b.key));
  let reviews=0,correct=0,implied=0;const curve=[];
  for(const e of ordered){if(find(e.a)===find(e.b))continue;reviews++;if(positive(e)){correct++;implied+=merge(e.a,e.b);}if(protocol.budgets.includes(reviews))curve.push({reviews,correct,implied,all_pair_recall:implied/total});if(reviews===512)break;}
  variants[name]={pairs:edges.length,direct_positive_pairs:direct,direct_recall:direct/total,oracle_pair_recall:oracle/total,candidate_milliseconds:candidateMs,ranking_milliseconds:scoringMs,curve};
  console.log(category,name,JSON.stringify(variants[name]));
 }
 output.categories[category]=variants;
 await writeFile('../reports/blocking-ablation.json',JSON.stringify(output,null,2)+'\n');
}
