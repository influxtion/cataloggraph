// One fixed exploration follow-up; retain the prior policy unless both catalogs pass.
import {readFile,writeFile} from 'node:fs/promises';
import {groups,decide,contentKey} from '../src/review-core.js';
import {rankCheap} from '../src/triage.js';
import {rankReviewQueue,rankRefinementQueue} from '../src/review-policy.js';
import {groupMetrics} from './group-metrics.mjs';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const model=await read('dist/gate.json'),manifest=await read('dist/models/accurate-v2/manifest.json');
const protocol={status:'Exploratory follow-up after concentration audit; one fixed policy, no parameter sweep.',
 query:'Every 25 reviews, reveal up to 25 scores: first 5 eligible highest-fast-score pairs between two singleton components, then fill remaining slots with score-weighted component-gain queries. Maximum 512 neural calls; exact-content cache.',
 review:'Every fifth review chooses the highest score-tier-ranked pair between singleton components if available; other reviews use the existing coverage order.',
 feedback:'Perfect human labels; frozen native INT8 v2 scores and original candidate pool.',budgets:[64,128,256,512],
 promotion:'On BOTH categories at 512 reviews: macro entity pair recall at least progressive-coverage; at least 90% of targeted pair coverage; at least 95% of targeted correct reviews. Otherwise retain targeted policy and report this experiment.'};
await writeFile('../experiments/transfer-catalogs/balanced-protocol.json',JSON.stringify(protocol,null,2)+'\n',{flag:'wx'}).catch(async e=>{if(e.code!=='EEXIST'||JSON.stringify(await read('../experiments/transfer-catalogs/balanced-protocol.json'))!==JSON.stringify(protocol))throw e;});
const output={protocol,categories:{}};
for(const category of ['camera','notebook']){
 const records=await read(`../experiments/transfer-catalogs/${category}.json`),byId=new Map(records.map(r=>[r.id,r]));
 const raw=(await read(`../experiments/transfer-catalogs/${category}-candidates.json`)).edges,native=await read(`../experiments/transfer-catalogs/${category}-native-scores.json`);
 const edges=raw.map((e,i)=>({...e,index:i,content:contentKey(byId.get(e.a),byId.get(e.b))})),cheap=new Map(rankCheap(records,raw,model));
 const fast=Object.fromEntries(edges.map(e=>[e.content,cheap.get(e.key)])),gold=new Map();for(const r of records)gold.set(r.entity_id,(gold.get(r.entity_id)||0)+1);const total=[...gold.values()].reduce((s,n)=>s+n*(n-1)/2,0);
 let state={records,decisions:[],scores:{},fastScores:fast,revision:0},calls=0;const curve=[],started=performance.now();
 for(let reviewed=1;reviewed<=512;reviewed++){
  const singletons=new Set(groups(records,state.decisions).filter(g=>g.length===1).flat()),fresh=e=>singletons.has(e.a)&&singletons.has(e.b);
  if((reviewed-1)%25===0&&calls<512){
   const ranked=rankRefinementQueue(records,state.decisions,edges,state.scores,fast,model.threshold),explore=ranked.filter(fresh).sort((a,b)=>fast[b.content]-fast[a.content]||b.retrieval-a.retrieval||a.key.localeCompare(b.key)).slice(0,5);
   const selected=new Set(explore.map(e=>e.key)),next=[...explore,...ranked.filter(e=>!selected.has(e.key))].slice(0,25);
   for(const e of next){if(state.scores[e.content]||calls>=512)continue;calls++;state.scores[e.content]={probability:native[e.index],model:manifest.sha256};}
  }
  const coverage=rankReviewQueue(records,state.decisions,edges,state.scores,fast,manifest.threshold,'coverage');
  const e=reviewed%5===0?(rankReviewQueue(records,state.decisions,edges,state.scores,fast,manifest.threshold,'score').find(fresh)||coverage[0]):coverage[0];if(!e)break;
  state=decide(state,e.a,e.b,byId.get(e.a).entity_id===byId.get(e.b).entity_id?'match':'different');
  if(protocol.budgets.includes(reviewed)){const g=groups(records,state.decisions),implied=g.reduce((s,x)=>s+x.length*(x.length-1)/2,0);curve.push({reviews:reviewed,correct_reviews:state.decisions.filter(d=>d.action==='match').length,implied_positive_pairs:implied,all_pair_recall:implied/total,neural_calls:calls,nontrivial_groups:g.filter(x=>x.length>1).length,largest_group:Math.max(...g.map(x=>x.length))});}
 }
 output.categories[category]={curve,coverage_audit:groupMetrics(records,groups(records,state.decisions)),simulation_seconds:(performance.now()-started)/1000};console.log(category,JSON.stringify(curve.at(-1)));
}
const prior=await read('../reports/impact-refinement.json'),baseline=await read('../reports/progressive-review.json');
output.promotion_checks={};for(const category of ['camera','notebook']){
 const x=output.categories[category],t=prior.categories[category],b=baseline.categories[category]['progressive-coverage'];
 output.promotion_checks[category]={macro_recall:x.coverage_audit.macro_entity_pair_recall>=b.coverage_audit.macro_entity_pair_recall,pair_retention:x.curve.at(-1).implied_positive_pairs>=.9*t.curve.at(-1).implied_positive_pairs,merge_retention:x.curve.at(-1).correct_reviews>=.95*t.curve.at(-1).correct_reviews};
}
output.promote=Object.values(output.promotion_checks).every(x=>Object.values(x).every(Boolean));
await writeFile('../reports/balanced-review.json',JSON.stringify(output,null,2)+'\n');console.log('Promotion decision:',output.promote,JSON.stringify(output.promotion_checks));
