// Combine already measured blocking and adaptive querying under fixed budgets.
import {readFile,writeFile} from 'node:fs/promises';
import {groups,decide,contentKey} from '../src/review-core.js';
import {rankCheap} from '../src/triage.js';
import {rankReviewQueue,rankRefinementQueue} from '../src/review-policy.js';
import {groupMetrics} from './group-metrics.mjs';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const model=await read('dist/gate.json'),manifest=await read('dist/models/accurate-v2/manifest.json');
const protocol={status:'Exploratory combination study after original policy results; fixed before execution, no model or threshold tuning.',
 candidates:'Previously frozen expanded code-bridge candidates; same records and labels as original study.',
 variants:['cheap-coverage','progressive-coverage','targeted'],feedback:'Perfect human feedback; shared application queue functions and frozen native INT8 v2 scores revealed on request.',
 budgets:[64,128,256,512],refinement:'25 candidates at reviews 1,26,...,501; at most 512 neural calls. Ordinary progressive queries use the review queue; targeted queries use fast score times component-size product. Exact-content cache.',
 recommendation:'Recommend expanded targeted mode only if, on BOTH catalogs at 512 reviews, pair coverage is at least original targeted mode, correct reviews and macro entity recall each retain at least 95%, and neural calls are at most 512.'};
await writeFile('../experiments/transfer-catalogs/expanded-adaptive-protocol.json',JSON.stringify(protocol,null,2)+'\n',{flag:'wx'}).catch(async e=>{if(e.code!=='EEXIST'||JSON.stringify(await read('../experiments/transfer-catalogs/expanded-adaptive-protocol.json'))!==JSON.stringify(protocol))throw e;});
const output={protocol,categories:{}};
for(const category of ['camera','notebook']){
 const records=await read(`../experiments/transfer-catalogs/${category}.json`),byId=new Map(records.map(r=>[r.id,r]));
 const raw=(await read(`../experiments/transfer-catalogs/${category}-bridges-candidates.json`)).edges,native=await read(`../experiments/transfer-catalogs/${category}-bridges-native-scores.json`);
 const edges=raw.map((e,i)=>({...e,index:i,content:contentKey(byId.get(e.a),byId.get(e.b))})),cheap=new Map(rankCheap(records,raw,model));
 const fast=Object.fromEntries(edges.map(e=>[e.content,cheap.get(e.key)])),gold=new Map();for(const r of records)gold.set(r.entity_id,(gold.get(r.entity_id)||0)+1);const total=[...gold.values()].reduce((s,n)=>s+n*(n-1)/2,0);
 const result={};
 for(const variant of protocol.variants){
  let state={records,decisions:[],scores:{},fastScores:fast,revision:0},calls=0;const curve=[],started=performance.now();
  const queue=()=>rankReviewQueue(records,state.decisions,edges,state.scores,fast,manifest.threshold,'coverage');
  for(let reviewed=1;reviewed<=512;reviewed++){
   if(variant!=='cheap-coverage'&&(reviewed-1)%25===0&&calls<512){
    const next=(variant==='targeted'?rankRefinementQueue(records,state.decisions,edges,state.scores,fast,model.threshold):queue().filter(e=>!state.scores[e.content])).slice(0,25);
    for(const e of next){if(state.scores[e.content])continue;if(fast[e.content]>=model.threshold){if(calls>=512)break;calls++;}state.scores[e.content]={probability:native[e.index],model:manifest.sha256};}
   }
   const e=queue()[0];if(!e)break;
   state=decide(state,e.a,e.b,byId.get(e.a).entity_id===byId.get(e.b).entity_id?'match':'different');
   if(protocol.budgets.includes(reviewed)){const g=groups(records,state.decisions),implied=g.reduce((s,x)=>s+x.length*(x.length-1)/2,0);curve.push({reviews:reviewed,correct_reviews:state.decisions.filter(d=>d.action==='match').length,implied_positive_pairs:implied,all_pair_recall:implied/total,neural_calls:calls,nontrivial_groups:g.filter(x=>x.length>1).length,largest_group:Math.max(...g.map(x=>x.length))});}
  }
  result[variant]={curve,coverage_audit:groupMetrics(records,groups(records,state.decisions)),simulation_seconds:(performance.now()-started)/1000};console.log(category,variant,JSON.stringify(curve.at(-1)));
 }
 output.categories[category]=result;
}
const original=await read('../reports/impact-refinement.json');output.recommendation_checks={};
for(const category of ['camera','notebook']){
 const x=output.categories[category].targeted,t=original.categories[category];
 output.recommendation_checks[category]={pair_coverage:x.curve.at(-1).implied_positive_pairs>=t.curve.at(-1).implied_positive_pairs,correct_reviews:x.curve.at(-1).correct_reviews>=.95*t.curve.at(-1).correct_reviews,macro_recall:x.coverage_audit.macro_entity_pair_recall>=.95*t.coverage_audit.macro_entity_pair_recall,neural_budget:x.curve.at(-1).neural_calls<=512};
}
output.recommend=Object.values(output.recommendation_checks).every(x=>Object.values(x).every(Boolean));
await writeFile('../reports/expanded-adaptive.json',JSON.stringify(output,null,2)+'\n');console.log('Expanded recommendation:',output.recommend,JSON.stringify(output.recommendation_checks));
