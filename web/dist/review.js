import {importCSV,candidates,canonical,contentKey,edgeKey,codes,groups,decide,edit,exportCSV,validDecisions,unresolvedEdges} from './review-core.js';
import {rankAudits,repairBridge,undoRepair,previewRepair} from './group-audit.js';
import {vetoPlan,vetoStatus} from './veto-audit.js';
import {rankRepairAudits} from './repair-policy.js';
import {gateScore} from './gate.js';
import {codeBridges} from './code-bridges.js';
import {rankReviewQueue,rankRefinementQueue} from './review-policy.js';
const $=id=>document.getElementById(id);
const el=(tag,text,cls)=>{const n=document.createElement(tag); if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;};
let state={records:[],decisions:[],revision:0,name:'',scores:{}}, edges=[], selected=null, busy=false, cancelled=false, model=null, editing=null;
let auditing=null,auditRows=null,auditRevision=-1;
let auditSession=null;
let worker=null, serial=0, recordMap=new Map(), gate=null; const pending=new Map();
function status(text,error=false){$('status').textContent=text;$('status').classList.toggle('error',error);}
const dbReady=new Promise((resolve,reject)=>{const r=indexedDB.open('cataloggraph-workspace',1);r.onupgradeneeded=()=>r.result.createObjectStore('workspace');r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);});
async function save(next=state){const db=await dbReady;await new Promise((resolve,reject)=>{const tx=db.transaction('workspace','readwrite');tx.objectStore('workspace').put(next,'active');tx.oncomplete=resolve;tx.onerror=()=>reject(tx.error);tx.onabort=()=>reject(tx.error||new Error('Workspace save was interrupted.'));});$('saved').textContent='Saved on this device';}
async function persist(next){await save(next);state=next;}
async function mutate(run){if(busy)return;busy=true;render();try{await run();}catch(error){status(error.message,true);}finally{busy=false;render();}}
async function restore(){const db=await dbReady;return new Promise((resolve,reject)=>{const r=db.transaction('workspace').objectStore('workspace').get('active');r.onsuccess=()=>resolve(r.result);r.onerror=()=>reject(r.error);});}
function call(type,data={}){
  if(!worker){worker=new Worker(new URL('./inference-worker.js',import.meta.url),{type:'module'});worker.onmessage=({data})=>{if(data.progress){$('model-status').textContent=data.progress;return;}const p=pending.get(data.id);if(p){pending.delete(data.id);data.error?p.reject(new Error(data.error)):p.resolve(data.result);}};worker.onerror=e=>{for(const p of pending.values())p.reject(new Error(e.message||'Inference worker failed.'));pending.clear();worker.terminate();worker=null;};}
  const id=++serial;return new Promise((resolve,reject)=>{pending.set(id,{resolve,reject});worker.postMessage({id,type,...data});});
}
function byId(){return recordMap;}
function scored(edge){return state.scores[edge.content];}
function queue(){return rankReviewQueue(state.records,state.decisions,edges,state.scores,state.fastScores,model?.threshold??.5,state.reviewMode||'score');}
function recompute(){auditRevision=-1;recordMap=new Map(state.records.map(r=>[r.id,r]));const initial=candidates(state.records);edges=(state.expanded?codeBridges(state.records,initial):initial).map(e=>({...e,content:contentKey(recordMap.get(e.a),recordMap.get(e.b))}));selected=null;render();}
function render(){
  const g=groups(state.records,state.decisions).filter(g=>g.length>1),q=queue();
  $('listing-count').textContent=state.records.length.toLocaleString();$('candidate-count').textContent=edges.length.toLocaleString();$('review-count').textContent=state.decisions.length;$('group-count').textContent=g.length;
  $('expand').disabled=busy||!state.records.length;$('expand').textContent=state.expanded?'Use standard search':'Expand search';$('quick').disabled=busy||!edges.length;$('rank').disabled=busy||!q.some(e=>!scored(e));$('export').disabled=!state.records.length;$('undo').disabled=busy||!state.decisions.length;$('sample').disabled=busy;$('csv').disabled=busy;
  $('review-mode').value=state.reviewMode||'score';$('review-mode').disabled=busy||!Object.keys(state.fastScores||{}).length;
  $('pair-list').replaceChildren(); $('queue-count').textContent=q.length+' remaining';
  if(!q.some(e=>e.key===selected))selected=q[0]?.key||null;
  const rows=byId();
  for(const e of q.slice(0,60)){const b=el('button',undefined,'pair-row'+(selected===e.key?' active':''));b.append(el('strong',rows.get(e.a).title),el('span',rows.get(e.b).title));const s=scored(e),fast=state.fastScores?.[e.content];b.append(el('em',s?(s.deferred?'Low priority · quick filter':'Neural score '+s.probability.toFixed(3)):fast!==undefined?'Quick score '+fast.toFixed(3):'Ready to score'));b.onclick=()=>{selected=e.key;render();};$('pair-list').append(b);}
  if(!q.length)$('pair-list').append(el('p',state.records.length?'All candidate pairs reviewed. Import another catalog or undo a review.':'Your review queue will appear here.','empty'));
  $('groups').replaceChildren();for(const ids of g){const box=el('div',undefined,'group');box.append(el('strong',ids.length+' confirmed listings'));ids.forEach(id=>box.append(el('div',rows.get(id).title)));$('groups').append(box);}if(!g.length)$('groups').append(el('p','Confirmed matches will appear here.','empty'));
  $('history').replaceChildren();state.decisions.slice(-20).reverse().forEach(d=>{const n=el('div',undefined,'history-row');n.append(el('strong',d.action==='match'?'Same product':'Different products'),el('div',rows.get(d.a).title+' / '+rows.get(d.b).title),el('span',new Date(d.at).toLocaleString()));$('history').append(n);});if(!state.decisions.length)$('history').append(el('p','No decisions yet.','empty'));
  renderPair();renderCatalog();renderAudits();
}
function renderPair(){
  const e=edges.find(e=>e.key===selected), target=$('pair-detail');target.replaceChildren();$('decision-controls').hidden=!e;$('score').textContent='';
  if(!e){$('pair-heading').textContent='Choose a pair to inspect';target.append(el('p','See listing details and model-number evidence before making a decision.','empty'));return;}
  $('pair-heading').textContent='Do these describe the same product?';const rows=byId(), a=rows.get(e.a),b=rows.get(e.b),s=scored(e);
  const fast=state.fastScores?.[e.content];$('score').textContent=s?(s.deferred?'Low priority':'Neural '+s.probability.toFixed(3)):fast!==undefined?'Quick '+fast.toFixed(3):'Not scored';const cards=el('div',undefined,'cards');
  for(const [i,r] of [a,b].entries()){const card=el('article',undefined,'product');card.append(el('div',i?'LISTING B':'LISTING A','label'),el('h3',r.title));const dl=el('dl');for(const [label,value] of [['Brand',r.brand],['SKU',r.sku],['Variant',r.variant],['Source',r.source]])if(value)dl.append(el('dt',label),el('dd',value));card.append(dl);if(r.description)card.append(el('p',r.description,'description'));const editButton=el('button','Edit listing');editButton.disabled=busy;editButton.onclick=()=>openEdit(r.id);card.append(editButton);cards.append(card);}target.append(cards);
  const evidence=el('div',undefined,'evidence'),ca=codes(a),cb=codes(b),common=ca.filter(c=>cb.includes(c));evidence.append(el('strong','Text evidence'));
  evidence.append(el('div',common.length?'Shared model-like tokens: '+common.join(', '):ca.length&&cb.length?'Different model-like tokens: '+ca.join(', ')+' vs '+cb.join(', '):'No shared model number detected. Inspect the listing details.'));
  if(e.origin==='code-bridge')evidence.append(el('div','Found by expanded search through a shared model-like token. A shared token alone does not establish product identity.'));
  const confirmed=groups(state.records,state.decisions),left=confirmed.find(g=>g.includes(a.id))?.length||1,right=confirmed.find(g=>g.includes(b.id))?.length||1;
  if(left>1||right>1)evidence.append(el('div',`This review would connect groups of ${left} and ${right} listings, implying ${(left*right).toLocaleString()} additional same-product relationships. Inspect the group members below before confirming.`));
  if(a.variant||b.variant)evidence.append(el('div','Variants: '+(a.variant||'unspecified')+' / '+(b.variant||'unspecified')+'. Confirm identity at the variant level.'));
  if(s&&!s.deferred)evidence.append(el('div','Neural score computed on this device. Text clues above are independent checks, not a model explanation.'));
  if(!s){if(fast!==undefined)evidence.append(el('div','Quick ranking compares text, brand, numbers and specification overlap. Neural refinement checks both listings together.'));const refine=el('button','Refine this pair');refine.disabled=busy;refine.onclick=()=>forceScore(e);evidence.append(refine);}
  if(s?.deferred){evidence.append(el('div','The inexpensive filter deferred this pair. You can review it manually or request the full neural model.'));const force=el('button','Run full model on this pair');force.disabled=busy;force.onclick=()=>forceScore(e);evidence.append(force);}
  target.append(evidence);$('accept').disabled=busy;$('reject').disabled=busy;
}

function renderAudits(){
 $('audit-groups').disabled=busy||!state.decisions.some(d=>d.action==='match');
 $('undo-repair').hidden=!state.repairUndo;
 $('undo-repair').disabled=busy||!state.repairUndo||JSON.stringify(state.decisions)!==JSON.stringify(state.repairUndo.after);
 if(auditRevision!==state.revision){auditRows=null;$('audit-list').replaceChildren(el('p','Run an audit to inspect the current merge decisions.','empty'));}
 if(!auditRows)return;
 const checked=new Set((state.audits||[]).filter(a=>a.revision===state.revision).map(a=>a.key));
 const queue=rankRepairAudits(state.records,state.decisions,auditRows,$('audit-order').value,checked);$('audit-list').replaceChildren();
 for(const d of queue.slice(0,5)){const row=el('div',undefined,'audit-row'),text=el('div');
  text.append(el('strong',d.relationships.toLocaleString()+' relationships depend on this merge'),el('p',byId().get(d.a).title+' / '+byId().get(d.b).title),el('small',`Separates ${d.leftSize} and ${d.rightSize} listings · ${d.witnesses.length} candidate checks available`));
  const button=el('button','Inspect merge');button.disabled=busy;button.onclick=()=>openAudit(d);row.append(text,button);$('audit-list').append(row);
 }
 if(!queue.length)$('audit-list').append(el('p','All current merge bridges have been checked. New reviews or edits make them eligible again.','empty'));
}
function openAudit(d){
 auditing=d;const target=$('audit-detail');target.replaceChildren();const parts=previewRepair(state,d.key),rows=byId();
 target.append(el('p',`Splitting this merge removes ${parts.relationships.toLocaleString()} implied relationships and preserves the reviewed connections inside each side.`));
 const cards=el('div',undefined,'cards');for(const [label,ids,endpoint] of [['First group',parts.left,d.a],['Second group',parts.right,d.b]]){
  const card=el('article',undefined,'product');card.append(el('h3',label+' · '+ids.length+(ids.length===1?' listing':' listings')),el('strong',rows.get(endpoint).title),el('p',rows.get(endpoint).description||'No description available.','description'));
  const endpointRecord=rows.get(endpoint),dl=el('dl');
  for(const [name,value] of [['Brand',endpointRecord.brand],['SKU',endpointRecord.sku],['Variant',endpointRecord.variant],['Source',endpointRecord.source]])if(value)dl.append(el('dt',name),el('dd',value));card.append(dl);
  const members=el('details'),summary=el('summary','Show every group member');members.append(summary);
  for(const id of ids){const r=rows.get(id),member=el('p',r.title);if(r.variant||r.sku)member.append(el('br'),el('small',[r.variant?'Variant: '+r.variant:'',r.sku?'SKU: '+r.sku:''].filter(Boolean).join(' · ')));members.append(member);}
  card.append(members);cards.append(card);
 }target.append(cards);
 const evidence=el('div',undefined,'evidence'),own=state.scores[d.content],source=own&&!own.deferred?'Neural':state.fastScores?.[d.content]!==undefined?'Quick':null;
 evidence.append(el('strong','Candidate counterevidence'),el('p',source?source+' merge score: '+d.probability.toFixed(3)+'. This is not a calibrated probability of reviewer error.':'This merge has no model score. Score-based audit ordering uses a neutral fallback.'));
 for(const w of d.witnesses)evidence.append(el('p',`${rows.get(w.a).title} / ${rows.get(w.b).title} · score ${w.probability.toFixed(3)}`));
 if(!d.witnesses.length)evidence.append(el('p','No unreviewed candidate crosses this connection. Inspect the group members directly.'));
 target.append(evidence);
 const questions=vetoPlan(state.records,state.decisions,d,'strict3');
 auditSession={key:d.key,revision:state.revision,questions,answers:[]};
 const crossCheck=el('section',undefined,'audit-crosscheck');crossCheck.id='audit-crosscheck';target.append(crossCheck);renderCrossCheck();
 $('audit-dialog').showModal();
}
function renderCrossCheck(){
 const target=$('audit-crosscheck');if(!target||!auditSession)return;target.replaceChildren();
 target.append(el('h3','Conservative cross-check with other listings'));
 const unique=new Set(auditSession.questions.slice(0,3).map(q=>q.content));
 if(unique.size<3||auditSession.questions.slice(0,3).some(q=>q.key===auditSession.key)){
  target.append(el('p','This connection has too few independent listing paths for a guided cross-check. Inspect the group members or ask another reviewer before changing it.'));return;
 }
 target.append(el('p','These alternative pairs cross the same merge through separate paths. They can expose an assumption hidden in the original pair. All three must indicate different products before the cross-check supports a split. Any matching answer stops the check. Your answers provide review guidance; they are not independent reviewer votes or a guarantee of correctness.','small'));
 const result=vetoStatus(auditSession.answers.map(a=>a.answer),auditSession.questions.length);
 if(result!=='pending'){
  target.append(el('strong',result==='split'?'The cross-check supports inspecting a split.':'The cross-check does not support splitting this merge.'));
  target.append(el('p','No groups have changed. Make the final decision using the controls below.'));
  const reset=el('button','Restart cross-check');reset.onclick=()=>{auditSession.answers=[];renderCrossCheck();};target.append(reset);return;
 }
 const q=auditSession.questions[auditSession.answers.length],rows=byId(),cards=el('div',undefined,'cards');
 target.append(el('p',`Identity check ${auditSession.answers.length+1} of 3 · alternative listing pair`));
 for(const id of [q.a,q.b]){const r=rows.get(id),card=el('article',undefined,'product');card.append(el('strong',r.title),el('p',r.source||'Source unspecified','small'));
  if(r.sku||r.variant)card.append(el('p',[r.sku?'SKU: '+r.sku:'',r.variant?'Variant: '+r.variant:''].filter(Boolean).join(' · ')));
  const detail=el('details');detail.append(el('summary','Inspect listing details'),el('p',r.description||'No description available.','description'));card.append(detail);cards.append(card);
 }target.append(cards);
 const controls=el('div',undefined,'dialog-actions');
 for(const [text,answer] of [['Same product',true],['Different products',false]]){const button=el('button',text);button.onclick=()=>{
  if(state.revision!==auditSession.revision){target.replaceChildren(el('p','The catalog changed. Close this dialog and run a fresh audit.'));return;}
  auditSession.answers.push({key:q.key,answer,at:new Date().toISOString()});renderCrossCheck();
 };controls.append(button);}
 const unsure=el('button','Unsure — inspect manually');unsure.onclick=()=>{target.replaceChildren(el('h3','Manual review needed'),el('p','No decision was inferred. Inspect the group members or ask another reviewer.'));};controls.append(unsure);target.append(controls);
}
$('audit-order').onchange=renderAudits;
$('audit-groups').onclick=()=>mutate(async()=>{
 const auditor=new Worker('./audit-worker.js',{type:'module'});
 status('Checking confirmed connections and candidate evidence...');
 try{
  const result=await new Promise((resolve,reject)=>{
   auditor.onmessage=({data})=>data.error?reject(Error(data.error)):resolve(data);
   auditor.onerror=e=>reject(Error(e.message||'Group audit failed.'));
   auditor.postMessage({records:state.records,decisions:state.decisions,edges,scores:state.scores,fastScores:state.fastScores});
  });
  auditRows=result.bridges;auditRevision=state.revision;
  status('Group audit ready. Inspect a merge before deciding whether to split.');
 }finally{auditor.terminate();}
});
$('audit-keep').onclick=()=>mutate(async()=>{if(!auditing)return;await persist({...state,audits:[...(state.audits||[]),{key:auditing.key,revision:state.revision}]});$('audit-dialog').close();status('Merge retained and marked checked for this catalog revision.');});
$('audit-split').onclick=()=>mutate(async()=>{if(!auditing)return;const preview=previewRepair(state,auditing.key);await persist(repairBridge(state,auditing.key));$('audit-dialog').close();selected=null;status(`Group split. Removed ${preview.relationships.toLocaleString()} implied relationships; unrelated reviews preserved. You can undo this repair.`);});
$('close-audit').onclick=()=>$('audit-dialog').close();
$('undo-repair').onclick=()=>mutate(async()=>{await persist(undoRepair(state));status('Group repair undone. The previous reviewed groups are restored.');});

function renderCatalog(){const query=$('filter').value.toLowerCase();const target=$('catalog-list');target.replaceChildren();const filtered=state.records.filter(r=>(r.title+' '+r.sku).toLowerCase().includes(query));for(const r of filtered.slice(0,80)){const row=el('div',undefined,'catalog-row'),text=el('div',r.title);text.append(el('small',r.id));const button=el('button','Edit');button.disabled=busy;button.onclick=()=>openEdit(r.id);row.append(text,button);target.append(row);}if(filtered.length>80)target.append(el('p','Showing 80 of '+filtered.length+' listings. Narrow your search.','small'));}
function openEdit(id){editing=id;const r=byId().get(id);for(const k of ['title','brand','description'])$('edit-form').elements[k].value=r[k]||'';$('edit-dialog').showModal();}
async function importText(text,name){if(state.decisions.length&&!confirm('Replace the current workspace? Export first to keep these reviewed groups.'))return;const {records,skipped}=importCSV(text);await persist({records,decisions:[],revision:state.revision+1,name,scores:{}});recompute();status(`Imported ${records.length} listings from ${name}. ${skipped?skipped+' image-only rows skipped. ':''}Rank candidates to run the model.`);}
$('csv').onchange=e=>mutate(async()=>{try{const file=e.target.files[0];if(file){if(file.size>20*1024*1024)throw new Error('Choose a CSV smaller than 20 MB.');await importText(await file.text(),file.name);}}finally{e.target.value='';}});
$('sample').onclick=()=>mutate(async()=>{const r=await fetch('./sample.csv');if(!r.ok)throw new Error('Sample catalog unavailable.');await importText(await r.text(),'ALASKA monitor sample');});
$('expand').onclick=()=>mutate(async()=>{const before=edges.length;await persist({...state,expanded:!state.expanded});recompute();status(state.expanded?`Expanded search added ${(edges.length-before).toLocaleString()} candidate pairs through shared model-like tokens. This can recover missed matches and introduce more unrelated pairs. Quick-rank again to include them.`:'Standard search restored. Your confirmed reviews and groups are preserved.');});
$('review-mode').onchange=e=>{const mode=e.target.value;return mutate(async()=>{await persist({...state,reviewMode:mode});selected=null;status(state.reviewMode==='coverage'?'Coverage order connects larger confirmed groups among similarly scored pairs. Every merge still requires your review.':'Review queue sorted by match score.');});};
$('quick').onclick=async()=>{
 busy=true;render();$('progress').hidden=false;$('progress').max=edges.length;$('progress').value=0;
 const triage=new Worker('./triage-worker.js',{type:'module'});
 try{
  const result=await new Promise((resolve,reject)=>{
   triage.onmessage=({data})=>{if(data.progress){$('progress').value=data.progress;status(`Quick ranking ${data.progress.toLocaleString()} of ${edges.length.toLocaleString()} candidate pairs…`);}else if(data.error)reject(Error(data.error));else resolve(data);};
   triage.onerror=e=>reject(Error(e.message||'Quick ranking failed.'));
   triage.postMessage({records:state.records,edges:edges.map(({key,a,b})=>({key,a,b}))});
  });
  const lookup=new Map(edges.map(e=>[e.key,e.content]));
  await persist({...state,fastScores:Object.fromEntries(result.scores.map(([key,p])=>[lookup.get(key),p])),fastVersion:result.version});
  auditRevision=-1;selected=null;status(`Quick-ranked ${edges.length.toLocaleString()} pairs in ${(result.milliseconds/1000).toFixed(2)} seconds. Refine promising pairs with the neural model, or start reviewing.`);
 }catch(error){status(error.message,true);}finally{triage.terminate();busy=false;$('progress').hidden=true;render();}
};
$('rank').onclick=async()=>{
  busy=true;cancelled=false;$('cancel').hidden=false;render();const revision=state.revision;
  try{gate=gate||await (await fetch('./gate.json')).json();model=await call('load');$('model-status').textContent='Model ready · quantized RoBERTa · runs locally';
    state.scores=Object.fromEntries(Object.entries(state.scores).filter(([k,v])=>v.model===model.sha256));
    const next=(state.reviewMode==='coverage'?rankRefinementQueue(state.records,state.decisions,edges,state.scores,state.fastScores,gate.neural_sha256===model.sha256?gate.threshold:0):queue().filter(e=>!scored(e))).slice(0,25),rows=byId();
    if(!next.length){status('No eligible candidates need refinement. Continue reviewing or switch to score order.');return;}
    $('progress').hidden=false;$('progress').max=next.length;$('progress').value=0;let elapsed=0;
    let neuralCalls=0,deferred=0;
    for(let i=0;i<next.length&&!cancelled;i++){const e=next[i];if(scored(e)){$('progress').value=i+1;continue;}const pair=[rows.get(e.a),rows.get(e.b)];
      if(gate.neural_sha256===model.sha256&&gateScore(gate,pair)<gate.threshold){state.scores[e.content]={probability:0,model:model.sha256,deferred:true};deferred++;}
      else{const result=await call('score',{pairs:[pair]});if(state.revision!==revision)throw new Error('Catalog changed during scoring. Retry on the current catalog.');elapsed+=result.milliseconds;state.scores[e.content]={probability:result.probabilities[0],model:result.model};neuralCalls++;}
      $('progress').value=i+1;status(`Ranked ${i+1} of ${next.length} pairs · ${neuralCalls} neural calls · ${deferred} deferred · ${(elapsed/1000).toFixed(1)} seconds of inference`);render();}
    await save();selected=null;if(cancelled)status('Scoring stopped. Completed scores are saved.');else status('Ranking complete. Review the suggestions and confirm product identity.');
  }catch(e){status(e.message,true);}finally{auditRevision=-1;busy=false;$('cancel').hidden=true;$('progress').hidden=true;render();}
};
async function forceScore(e){busy=true;render();try{model=await call('load');const rows=byId();const r=await call('score',{pairs:[[rows.get(e.a),rows.get(e.b)]]});state.scores[e.content]={probability:r.probabilities[0],model:r.model};await save();status('Full neural score computed for the selected pair.');auditRevision=-1;}catch(error){status(error.message,true);}finally{busy=false;render();}}
$('cancel').onclick=()=>{cancelled=true;status('Stopping after the current inference batch…');};
async function review(action){const e=edges.find(e=>e.key===selected);if(!e)return;return mutate(async()=>{await persist(decide(state,e.a,e.b,action));selected=null;status(action==='match'?'Match confirmed. Reviewed groups updated.':'Marked as different products. This pair also blocks conflicting transitive merges.');});}
$('accept').onclick=()=>review('match');$('reject').onclick=()=>review('different');$('skip').onclick=()=>{const q=queue(),i=q.findIndex(e=>e.key===selected);selected=q[(i+1)%q.length]?.key;render();};
$('undo').onclick=()=>mutate(async()=>{await persist({...state,decisions:state.decisions.slice(0,-1),revision:state.revision+1});status('Last review undone. Groups rebuilt from the remaining decisions.');});
$('edit-form').onsubmit=e=>{e.preventDefault();const patch=Object.fromEntries(new FormData(e.target).entries());return mutate(async()=>{const before=state.decisions.length;await persist(edit(state,editing,patch));$('edit-dialog').close();recompute();status(`Listing updated. ${before-state.decisions.length} affected reviews invalidated; unrelated reviews preserved.`);});};
$('close-edit').onclick=()=>$('edit-dialog').close();$('filter').oninput=renderCatalog;
$('export').onclick=()=>{const url=URL.createObjectURL(new Blob([exportCSV(state)],{type:'text/csv;charset=utf-8'}));const a=el('a');a.href=url;a.download='cataloggraph-reviewed-groups.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);status('Exported reviewed groups. Your source store has not been modified.');};
$('clear').onclick=()=>{if(busy)return status('Stop scoring before clearing the workspace.',true);if(!confirm('Clear imported listings and reviews from this device?'))return;return mutate(async()=>{await persist({records:[],decisions:[],scores:{},revision:state.revision+1,name:''});recompute();status('Workspace cleared.');});};
$('clear-cache').onclick=async()=>{if(busy)return status('Stop scoring before clearing the model cache.',true);await call('clear-cache');status('Downloaded model cache cleared. The current tab can keep using its loaded model.');};
try{const saved=await restore();if(saved){state=saved;state.decisions=validDecisions(state.records,state.decisions);const m=await (await fetch('./models/accurate-v2/manifest.json')).json();model=m;state.scores=Object.fromEntries(Object.entries(state.scores).filter(([k,v])=>v.model===m.sha256));recompute();$('saved').textContent='Restored from this device';status('Restored '+state.records.length+' listings and '+state.decisions.length+' reviews.');}}catch(e){status('Could not restore the workspace: '+e.message,true);}
render();
