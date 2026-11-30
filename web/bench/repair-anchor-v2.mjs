// Controlled secondary-review experiment; selectors never receive gold identities.
import {readFile,writeFile,mkdir,access} from 'node:fs/promises';
import {createHash} from 'node:crypto';
import {groups,decide,contentKey,codes} from '../src/review-core.js';
import {rankCheap} from '../src/triage.js';
import {rankReviewQueue,rankRefinementQueue} from '../src/review-policy.js';
import {auditBridges,rankAudits,repairBridge} from '../src/group-audit.js';
import {comparisonAnchors,anchorOutcome} from '../src/anchor-audit-v2.js';
import {rankRepairAudits,confirmationStatus} from '../src/repair-policy.js';
import {auditChallenges} from '../src/audit-challenges-v3.js';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const [category,phase='development']=process.argv.slice(2);
if(!['camera','notebook','monitor'].includes(category)||!['development','evaluation'].includes(phase))throw Error('Invalid category or phase');
const protocol=await read('../reports/repair-anchor-protocol.json'),model=await read('dist/gate.json'),manifest=await read('dist/models/accurate-v2/manifest.json');
if(!protocol[phase].categories.includes(category))throw Error('Category excluded from this phase');
if(phase==='evaluation')await access('../reports/repair-anchor-selection.json');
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
const seeds=protocol[phase].seeds,rate=protocol.rate;
const folder=`../experiments/repair-anchor-v2/${phase}`;await mkdir(folder,{recursive:true});const results=[];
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
 for(const method of protocol.methods){
  const ranking=method==='support'?'support-risk':method==='impact'?'impact':'identifier-impact',strategy=['support','impact'].includes(method)?'sequential':method==='direct'?'confirmed':'diverse';
  const traceFile=`${folder}/${name}-${method}-trace.json`;let saved;
  try{saved=await read(traceFile);}catch(e){if(e.code!=='ENOENT')throw e;}
  if(saved){trial.methods[method]=saved.summary;continue;}
  let state={records,decisions:initial.decisions,scores:initial.scores,fastScores:fast,revision:512},used=0;
  const checked=new Set(),trace=[],started=performance.now();let bridges=null;
  while(used+(['confirmed','diverse'].includes(strategy)?4:3)<=protocol.budget){
   if(!bridges)bridges=auditBridges(records,state.decisions,edges,state.scores,fast);
   const ranked=rankRepairAudits(records,state.decisions,bridges,ranking,checked);
   const d=ranked[0];if(!d)break;checked.add(d.key);
   const internal=auditChallenges(records,state.decisions,d),hasInternal=internal.length===3&&internal.every(q=>q.key!==d.key)&&new Set(internal.map(q=>q.content)).size===3;
   let forceDirect=false;
   if(method.startsWith('anchor')||(method.startsWith('hybrid')&&!hasInternal)){
    const required=Number(method.match(/\d/)[0]),threshold=Number(method.split('-')[1]),anchors=comparisonAnchors(records,edges,fast,d,{threshold});
    if(anchors.length>=required){
     let contrasts=0;const answers=[],anchorVotes=[];
     for(const anchor of anchors){if(used+2>protocol.budget)break;const pairAnswers=[];
      for(const q of anchor.questions){const answer=vote(q,'secondary-'+answers.length);used++;answers.push({a:q.a,b:q.b,key:q.key,content:q.content,sourceKey:sourceKey(q),answer,truth:gold.get(q.a)===gold.get(q.b)});pairAnswers.push(answer);}
      const outcome=anchorOutcome(...pairAnswers);anchorVotes.push({id:anchor.id,outcome});if(outcome==='contrast')contrasts++;if(outcome==='same'||contrasts>=required)break;
     }
     const split=contrasts>=required;if(split){state=repairBridge(state,d.key);bridges=null;}
     trace.push({key:d.key,relationships:d.relationships,split,questions:answers,used,anchorVotes,required});continue;
    }
    forceDirect=true;
   }
   const questions=forceDirect?[d,d,d]:strategy==='diverse'?internal:[d,d,d];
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
 results.push(trial);await writeFile(`../reports/repair-anchor-v2-${phase}-${category}.json`,JSON.stringify({protocol,phase,category,trials:results},null,2)+'\n');console.log(name,JSON.stringify({initial:initial.metrics.false_pairs,after:Object.fromEntries(Object.entries(trial.methods).map(([k,v])=>[k,[v.false_pairs,v.true_pairs,v.judgments]])),initial_seconds:initial.seconds}));
}
