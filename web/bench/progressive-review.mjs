// Replay the actual queue implementation with a fixed budget of revealed scores.
import {readFile,writeFile} from 'node:fs/promises';
import {groups,decide,contentKey} from '../src/review-core.js';
import {rankCheap} from '../src/triage.js';
import {rankReviewQueue} from '../src/review-policy.js';
import {groupMetrics} from './group-metrics.mjs';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const model=await read('dist/gate.json'),manifest=await read('dist/models/accurate-v2/manifest.json');
const protocol={status:'Exploratory follow-up; configuration fixed before replay.',implementation:'Imports the same pure review queue used by the browser application.',
 variants:['cheap-score','cheap-coverage','full-score','full-coverage','progressive-score','progressive-coverage'],
 refinement:'At review 1,26,...,501, refine up to 25 unscored unresolved pairs in current queue order. At most 512 neural calls. Cheap gate and exact-content caching are applied.',
 coverage:'Neural-positive / unscored / neural-negative priority; within tier, probability buckets of width .05, then confirmed component-size product, then score, BM25 and stable edge key.',
 feedback:'Perfect human labels; propagate positive and negative constraints.',
 score_runtime:'Frozen native INT8 v2 probabilities. This is queue replay, not a new WebAssembly neural evaluation.',budgets:[64,128,256,512],gate:model.threshold,neural_threshold:manifest.threshold};
const output={protocol,categories:{}};
await writeFile('../experiments/transfer-catalogs/progressive-protocol.json',JSON.stringify(protocol,null,2)+'\n',{flag:'wx'}).catch(async e=>{if(e.code!=='EEXIST'||JSON.stringify(await read('../experiments/transfer-catalogs/progressive-protocol.json'))!==JSON.stringify(protocol))throw e;});
for(const category of ['camera','notebook']){
 const records=await read(`../experiments/transfer-catalogs/${category}.json`),byId=new Map(records.map(r=>[r.id,r]));
 const raw=(await read(`../experiments/transfer-catalogs/${category}-candidates.json`)).edges,native=await read(`../experiments/transfer-catalogs/${category}-native-scores.json`);
 const edges=raw.map((e,i)=>({...e,index:i,content:contentKey(byId.get(e.a),byId.get(e.b))}));
 const cheap=new Map(rankCheap(records,edges,model));const fast=Object.fromEntries(edges.map(e=>[e.content,cheap.get(e.key)]));
 const gold=new Map();for(const r of records)gold.set(r.entity_id,(gold.get(r.entity_id)||0)+1);const total=[...gold.values()].reduce((s,n)=>s+n*(n-1)/2,0);
 const result={};
 for(const variant of protocol.variants){
  let state={records,decisions:[],scores:{},fastScores:fast,revision:0},calls=0;const curve=[],mode=variant.endsWith('coverage')?'coverage':'score',started=performance.now();
  function reveal(e,limit=Infinity){if(state.scores[e.content])return;if(cheap.get(e.key)>=model.threshold){if(calls>=limit)return;calls++;}state.scores[e.content]={probability:native[e.index],model:manifest.sha256};}
  if(variant.startsWith('full'))for(const e of edges)reveal(e);
  const queue=()=>rankReviewQueue(records,state.decisions,edges,state.scores,fast,manifest.threshold,mode);
  for(let reviewed=1;reviewed<=512;reviewed++){
   if(variant.startsWith('progressive')&&(reviewed-1)%25===0){const next=queue().filter(e=>!state.scores[e.content]).slice(0,25);for(const e of next)reveal(e,512);}
   const e=queue()[0];if(!e)break;
   const truth=byId.get(e.a).entity_id===byId.get(e.b).entity_id;state=decide(state,e.a,e.b,truth?'match':'different');
   if(protocol.budgets.includes(reviewed)){const g=groups(records,state.decisions),implied=g.reduce((s,x)=>s+x.length*(x.length-1)/2,0);curve.push({reviews:reviewed,correct_reviews:state.decisions.filter(d=>d.action==='match').length,implied_positive_pairs:implied,all_pair_recall:implied/total,neural_calls:calls,nontrivial_groups:g.filter(x=>x.length>1).length,largest_group:Math.max(...g.map(x=>x.length))});}
  }
  result[variant]={curve,coverage_audit:groupMetrics(records,groups(records,state.decisions)),simulation_seconds:(performance.now()-started)/1000};console.log(category,variant,JSON.stringify(curve.at(-1)));
 }
 output.categories[category]=result;await writeFile('../reports/progressive-review.json',JSON.stringify(output,null,2)+'\n');
}
