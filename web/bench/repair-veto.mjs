// Controlled secondary-review experiment; selectors never receive gold identities.
import {readFile,writeFile,mkdir,access} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {groups,decide,contentKey,codes} from '../src/review-core.js';
import {rankCheap} from '../src/triage.js';
import {rankReviewQueue,rankRefinementQueue} from '../src/review-policy.js';
import {auditBridges,rankAudits,repairBridge} from '../src/group-audit.js';
import {rankRepairAudits,confirmationStatus} from '../src/repair-policy.js';
import {vetoPlan,vetoStatus} from '../src/veto-audit.js';
import {auditChallenges} from '../src/audit-challenges-v3.js';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const [category,phase='development',shardArg,shardsArg]=process.argv.slice(2);
const shard=shardArg===undefined?null:Number(shardArg),shards=Number(shardsArg);
if(shard!==null&&(!Number.isInteger(shard)||!Number.isInteger(shards)||shards<1||shard<0||shard>=shards))throw Error('Invalid shard');
if(!['camera','notebook','monitor'].includes(category)||!['development','evaluation'].includes(phase))throw Error('Invalid category or phase');
const protocol=await read('../reports/repair-veto-protocol.json'),model=await read('dist/gate.json'),manifest=await read('dist/models/accurate-v2/manifest.json');
if(!protocol[phase].categories.includes(category))throw Error('Category excluded from this phase');
if(phase==='evaluation')await access('../reports/repair-veto-selection.json');
const selection=phase==='evaluation'?await read('../reports/repair-veto-selection.json'):null;
if(selection&&!selection.proceed_to_evaluation)throw Error('Development gate failed');
const prior=phase==='development'?await read(`../reports/repair-correlated-v4-development-${category}.json`):null;
const methods=selection?[...new Set([selection.baseline,selection.candidate,'identifier-impact/confirmed','identifier-impact/diverse'])]:protocol.candidate_rankings.flatMap(r=>protocol.candidate_rules.map(s=>r+'/'+s));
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
const seeds=protocol[phase].seeds.filter((_,i)=>shard===null||i%shards===shard),rate=protocol.rate;
const folder=`../experiments/repair-veto/${phase}`;await mkdir(folder,{recursive:true});const results=[];
for(const mode of Object.keys(protocol.noise))for(const seed of seeds){
 const sourceKey=e=>JSON.stringify([byId.get(e.a).source||'',byId.get(e.b).source||''].sort());
 function vote(e,reviewer){
  const shared=mode==='independent'?false:uniform('shared-v1',category,seed,mode,mode==='pair-shared'?e.content:sourceKey(e))<.02;
  const residual=mode==='independent'?rate:(rate-.02)/.98;
  const flip=shared||uniform('residual-v1',category,seed,mode,e.content,reviewer)<residual;
  return (gold.get(e.a)===gold.get(e.b))!==flip;
 }
 const name=`${category}-${mode}-${seed}`,file=`${folder}/${name}.json`;let initial;
 try{initial=await read(file);}catch(e){if(e.code!=='ENOENT')throw e;}
 if(!initial&&phase==='development'){try{initial=await read(`../experiments/repair-correlated/development/${name}.json`);await writeFile(file,JSON.stringify(initial));}catch(e){if(e.code!=='ENOENT')throw e;}}
 if(!initial){let state={records,decisions:[],scores:{},fastScores:fast,revision:0},calls=0,wrong=0;const started=performance.now();
  for(let reviewed=1;reviewed<=512;reviewed++){
   if((reviewed-1)%25===0&&calls<512){for(const e of rankRefinementQueue(records,state.decisions,edges,state.scores,fast,model.threshold).slice(0,25)){if(state.scores[e.content])continue;if(calls>=512)break;calls++;state.scores[e.content]={probability:native[e.index],model:manifest.sha256};}}
   const e=rankReviewQueue(records,state.decisions,edges,state.scores,fast,manifest.threshold,'coverage')[0];if(!e)break;
   const answer=vote(e,'initial');wrong+=Number(answer!==(gold.get(e.a)===gold.get(e.b)));state=decide(state,e.a,e.b,answer?'match':'different');
  }
  initial={decisions:state.decisions,scores:state.scores,calls,wrong,metrics:metrics(state),seconds:(performance.now()-started)/1000};await writeFile(file,JSON.stringify(initial));
 }
 const trial={category,mode,seed,initial:initial.metrics,initial_wrong_judgements:initial.wrong,initial_neural_calls:initial.calls,initial_seconds:initial.seconds,methods:{}};
 if(prior)trial.methods=structuredClone(prior.trials.find(t=>t.mode===mode&&t.seed===seed).methods);
 for(const method of methods){
  const [ranking,strategy]=method.split('/');
  const traceFile=`${folder}/${name}-${ranking}-${strategy}-trace.json`;let saved;
  try{saved=await read(traceFile);}catch(e){if(e.code!=='ENOENT')throw e;}
  if(saved){trial.methods[method]=saved.summary;continue;}
  let state={records,decisions:initial.decisions,scores:initial.scores,fastScores:fast,revision:512},used=0;
  const checked=new Set(),trace=[],started=performance.now();let bridges=null;
  while(used+(['confirmed','diverse','strict4'].includes(strategy)?4:3)<=protocol.budget){
   if(!bridges)bridges=auditBridges(records,state.decisions,edges,state.scores,fast);
   const ranked=rankRepairAudits(records,state.decisions,bridges,ranking,checked);
   const d=ranked[0];if(!d)break;checked.add(d.key);
   if(protocol.candidate_rules.includes(strategy)){
    const questions=vetoPlan(records,state.decisions,d,strategy);
    if(used+questions.length>protocol.budget)break;
    const answers=[];
    for(let i=0;i<questions.length;i++){const q=questions[i],answer=vote(q,'secondary-'+i);used++;answers.push({a:q.a,b:q.b,key:q.key,content:q.content,sourceKey:sourceKey(q),answer,truth:gold.get(q.a)===gold.get(q.b)});if(answer)break;}
    const split=vetoStatus(answers.map(q=>q.answer),questions.length)==='split';
    if(split){state=repairBridge(state,d.key);bridges=null;}
    trace.push({key:d.key,relationships:d.relationships,split,questions:answers,used,required:questions.length});continue;
   }
   const questions=strategy==='diverse'?auditChallenges(records,state.decisions,d):[d,d,d];
   const answers=[];for(let i=0;i<3;i++){const q=questions[i],answer=vote(q,'secondary-'+i);used++;answers.push({a:q.a,b:q.b,key:q.key,content:q.content,sourceKey:sourceKey(q),answer,truth:gold.get(q.a)===gold.get(q.b)});if((['sequential','confirmed','diverse'].includes(strategy)&&i===0&&answer)||(strategy==='unanimous'&&answer))break;}
   let negatives=answers.filter(a=>!a.answer).length;
   if(['confirmed','diverse'].includes(strategy)&&answers.length===3&&negatives===2){const q=d,answer=vote(q,'secondary-3');used++;answers.push({a:q.a,b:q.b,key:q.key,content:q.content,sourceKey:sourceKey(q),answer,truth:gold.get(q.a)===gold.get(q.b)});negatives+=Number(!answer);}
   const split=['confirmed','diverse'].includes(strategy)?confirmationStatus(answers.map(a=>a.answer))==='split':answers.length>=3&&negatives>=(strategy==='unanimous'?3:2);
   if(split){state=repairBridge(state,d.key);bridges=null;}
   trace.push({key:d.key,relationships:d.relationships,split,questions:answers,used});
  }
  const summary={...metrics(state),judgments:used,audited_bridges:trace.length,distinct_contents:new Set(trace.flatMap(t=>t.questions.map(q=>q.content))).size,distinct_sources:new Set(trace.flatMap(t=>t.questions.map(q=>q.sourceKey))).size,seconds:(performance.now()-started)/1000};
  trial.methods[method]=summary;await writeFile(traceFile,JSON.stringify({summary,trace}));
 }
 results.push(trial);await writeFile(`../reports/repair-veto-${phase}-${category}${shard===null?'':'-shard-'+shard}.json`,JSON.stringify({protocol,phase,category,trials:results},null,2)+'\n');console.log(name, 'complete',Object.keys(trial.methods).length,'methods');
}
