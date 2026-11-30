// Controlled secondary-review experiment; selectors never receive gold identities.
import {readFile,writeFile,mkdir,access} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {groups,decide,contentKey} from '../src/review-core.js';
import {rankCheap} from '../src/triage.js';
import {rankReviewQueue,rankRefinementQueue} from '../src/review-policy.js';
import {auditBridges,rankAudits,repairBridge} from '../src/group-audit.js';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const [category,phase='development']=process.argv.slice(2);
if(!['camera','notebook'].includes(category)||!['development','evaluation','sensitivity','parity'].includes(phase))throw Error('Usage: repair-review.mjs camera|notebook development|evaluation|sensitivity|parity');
const protocol=await read('../reports/repair-protocol-v2.json'),model=await read('dist/gate.json'),manifest=await read('dist/models/accurate-v2/manifest.json');
if(phase==='evaluation'||phase==='sensitivity')await access('../reports/repair-selection.json');
const source=await read(`../experiments/transfer-catalogs/${category}.json`),gold=new Map(source.map(r=>[r.id,r.entity_id]));
const records=source.map(({entity_id,...r})=>r),byId=new Map(records.map(r=>[r.id,r]));
const raw=(await read(`../experiments/transfer-catalogs/${category}-candidates.json`)).edges,native=await read(`../experiments/transfer-catalogs/${category}-native-scores.json`);
const edges=raw.map((e,i)=>({...e,index:i,content:contentKey(byId.get(e.a),byId.get(e.b))})),cheap=new Map(rankCheap(records,raw,model)),fast=Object.fromEntries(edges.map(e=>[e.content,cheap.get(e.key)]));
const uniform=(...parts)=>createHash('sha256').update(JSON.stringify(parts)).digest().readUInt32LE(0)/4294967296;
const goldSizes=new Map();for(const id of gold.values())goldSizes.set(id,(goldSizes.get(id)||0)+1);
const totalTrue=[...goldSizes.values()].reduce((s,n)=>s+n*(n-1)/2,0),duplicate=[...goldSizes].filter(([,n])=>n>1);
function metrics(state){let tp=0,fp=0,contaminated=0;const recovered=new Map();
 for(const g of groups(records,state.decisions)){const counts=new Map();for(const id of g)counts.set(gold.get(id),(counts.get(gold.get(id))||0)+1);let correct=0;
  for(const [id,n] of counts){const pairs=n*(n-1)/2;correct+=pairs;recovered.set(id,(recovered.get(id)||0)+pairs);}tp+=correct;fp+=g.length*(g.length-1)/2-correct;if(counts.size>1)contaminated++;
 }
 return {true_pairs:tp,false_pairs:fp,pair_precision:tp/Math.max(1,tp+fp),pair_recall:tp/totalTrue,macro_entity_recall:duplicate.reduce((s,[id,n])=>s+(recovered.get(id)||0)/(n*(n-1)/2),0)/duplicate.length,contaminated_groups:contaminated};
}
const seeds=phase==='development'?protocol.development.seeds:phase==='sensitivity'?protocol.evaluation.sensitivity_seeds:phase==='parity'?[0]:protocol.evaluation.seeds;
const rates=phase==='sensitivity'?protocol.evaluation.sensitivity_error_rates:phase==='parity'?[0]:[protocol.development.error_rate];
const folder=`../experiments/repair-v1/${phase}`;await mkdir(folder,{recursive:true});const results=[];
for(const rate of rates)for(const seed of seeds){
 const name=`${category}-${rate}-${seed}`,file=`${folder}/${name}.json`;let initial;
 try{initial=await read(file);}catch(e){if(e.code!=='ENOENT')throw e;}
 if(!initial){let state={records,decisions:[],scores:{},fastScores:fast,revision:0},calls=0,wrong=0;const started=performance.now();
  for(let reviewed=1;reviewed<=512;reviewed++){
   if((reviewed-1)%25===0&&calls<512){for(const e of rankRefinementQueue(records,state.decisions,edges,state.scores,fast,model.threshold).slice(0,25)){if(state.scores[e.content])continue;if(calls>=512)break;calls++;state.scores[e.content]={probability:native[e.index],model:manifest.sha256};}}
   const e=rankReviewQueue(records,state.decisions,edges,state.scores,fast,manifest.threshold,'coverage')[0];if(!e)break;
   const truth=gold.get(e.a)===gold.get(e.b),flip=uniform('first',category,seed,e.key)<rate;wrong+=Number(flip);state=decide(state,e.a,e.b,truth!==flip?'match':'different');
  }
  initial={decisions:state.decisions,scores:state.scores,calls,wrong,metrics:metrics(state),seconds:(performance.now()-started)/1000};await writeFile(file,JSON.stringify(initial));
 }
 const trial={category,rate,seed,initial:initial.metrics,initial_wrong_judgements:initial.wrong,initial_neural_calls:initial.calls,initial_seconds:initial.seconds,methods:{}};
 if(phase==='parity'){console.log(JSON.stringify(trial));const old=await read('../reports/impact-refinement.json');if(initial.metrics.true_pairs!==old.categories[category].curve.at(-1).implied_positive_pairs||initial.calls!==old.categories[category].curve.at(-1).neural_calls)throw Error('Queue optimization changed reference replay');continue;}
 for(const method of protocol.methods){let state={records,decisions:initial.decisions,scores:initial.scores,fastScores:fast,revision:512};const checked=new Set(),curve=[],trace=[],started=performance.now();
  for(let audit=1;audit<=32;audit++){
   const bridges=auditBridges(records,state.decisions,edges,state.scores,fast),available=bridges.filter(d=>!checked.has(d.key));
   const d=method==='random'?available.sort((a,b)=>uniform('random',category,seed,a.key)-uniform('random',category,seed,b.key))[0]:rankAudits(bridges,method,checked)[0];if(!d)break;checked.add(d.key);
   const truth=gold.get(d.a)===gold.get(d.b),votes=[0,1,2].map(v=>truth!==(uniform('audit',category,seed,d.key,v)<rate));
   const keep=votes.filter(Boolean).length>=2;if(!keep)state=repairBridge(state,d.key);
   trace.push({key:d.key,truth,votes,split:!keep,relationships:d.relationships,probability:d.probability,risk:d.risk,witnessRisk:d.witnessRisk});
   if(protocol.audit_judgement_budgets.includes(audit*3))curve.push({judgements:audit*3,audited_bridges:audit,...metrics(state)});
  }
  trial.methods[method]={curve,seconds:(performance.now()-started)/1000};await writeFile(`${folder}/${name}-${method}-trace.json`,JSON.stringify(trace));
 }
 results.push(trial);await writeFile(`../reports/repair-v2-${phase}-${category}.json`,JSON.stringify({protocol,phase,category,trials:results},null,2)+'\n');console.log(name,JSON.stringify({initial:initial.metrics.false_pairs,after:Object.fromEntries(Object.entries(trial.methods).map(([k,v])=>[k,v.curve.at(-1).false_pairs])),initial_seconds:initial.seconds}));
}
