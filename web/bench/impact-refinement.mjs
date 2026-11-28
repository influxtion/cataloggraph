// Fixed follow-up: spend neural calls on score-weighted component gains.
import {readFile,writeFile} from 'node:fs/promises';
import {groups,decide,contentKey} from '../src/review-core.js';
import {rankCheap} from '../src/triage.js';
import {rankReviewQueue,rankRefinementQueue} from '../src/review-policy.js';
import {groupMetrics} from './group-metrics.mjs';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const model=await read('dist/gate.json'),manifest=await read('dist/models/accurate-v2/manifest.json');
const protocol={status:'Exploratory follow-up after seeing progressive camera results; no model or threshold refit.',
 query:'Every 25 reviews, score up to 25 unscored unresolved candidates ordered by fast score * confirmed component-size product. Fast score must meet the frozen gate threshold. Cache exact pair contents. Maximum 512 neural calls.',
 review:'Same coverage queue as the prior progressive comparison.',feedback:'Perfect human labels; propagate positive and negative constraints.',
 implementation:'Shared rankReviewQueue and rankRefinementQueue functions; frozen native INT8 v2 scores revealed on demand.',budgets:[64,128,256,512]};
await writeFile('../experiments/transfer-catalogs/impact-refinement-protocol.json',JSON.stringify(protocol,null,2)+'\n',{flag:'wx'}).catch(async e=>{if(e.code!=='EEXIST'||JSON.stringify(await read('../experiments/transfer-catalogs/impact-refinement-protocol.json'))!==JSON.stringify(protocol))throw e;});
const output={protocol,categories:{}};
for(const category of ['camera','notebook']){
 const records=await read(`../experiments/transfer-catalogs/${category}.json`),byId=new Map(records.map(r=>[r.id,r]));
 const raw=(await read(`../experiments/transfer-catalogs/${category}-candidates.json`)).edges,native=await read(`../experiments/transfer-catalogs/${category}-native-scores.json`);
 const edges=raw.map((e,i)=>({...e,index:i,content:contentKey(byId.get(e.a),byId.get(e.b))})),cheap=new Map(rankCheap(records,raw,model));
 const fast=Object.fromEntries(edges.map(e=>[e.content,cheap.get(e.key)]));
 const gold=new Map();for(const r of records)gold.set(r.entity_id,(gold.get(r.entity_id)||0)+1);const total=[...gold.values()].reduce((s,n)=>s+n*(n-1)/2,0);
 let state={records,decisions:[],scores:{},fastScores:fast,revision:0},calls=0;const curve=[],started=performance.now();
 for(let reviewed=1;reviewed<=512;reviewed++){
  if((reviewed-1)%25===0&&calls<512){const next=rankRefinementQueue(records,state.decisions,edges,state.scores,fast,model.threshold).slice(0,25);for(const e of next){if(state.scores[e.content]||calls>=512)continue;calls++;state.scores[e.content]={probability:native[e.index],model:manifest.sha256};}}
  const e=rankReviewQueue(records,state.decisions,edges,state.scores,fast,manifest.threshold,'coverage')[0];if(!e)break;
  state=decide(state,e.a,e.b,byId.get(e.a).entity_id===byId.get(e.b).entity_id?'match':'different');
  if(protocol.budgets.includes(reviewed)){const g=groups(records,state.decisions),implied=g.reduce((s,x)=>s+x.length*(x.length-1)/2,0);curve.push({reviews:reviewed,correct_reviews:state.decisions.filter(d=>d.action==='match').length,implied_positive_pairs:implied,all_pair_recall:implied/total,neural_calls:calls,nontrivial_groups:g.filter(x=>x.length>1).length,largest_group:Math.max(...g.map(x=>x.length))});}
 }
 output.categories[category]={curve,coverage_audit:groupMetrics(records,groups(records,state.decisions)),simulation_seconds:(performance.now()-started)/1000};console.log(category,JSON.stringify(curve.at(-1)));
 await writeFile('../reports/impact-refinement.json',JSON.stringify(output,null,2)+'\n');
}
