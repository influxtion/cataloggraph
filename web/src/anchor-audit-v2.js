// Select comparison listings using only available candidate scores and catalog text.
import {contentKey,edgeKey,canonical} from './review-core.js';

export function comparisonAnchors(records,edges,fastScores,bridge,{threshold=.5,limit=5}={}){
 const rows=new Map(records.map(r=>[r.id,r])),support=new Map();
 for(const e of edges){let id;
  if(e.a===bridge.a||e.a===bridge.b)id=e.b;
  else if(e.b===bridge.a||e.b===bridge.b)id=e.a;
  else continue;
  if(id===bridge.a||id===bridge.b||canonical(rows.get(id))===canonical(rows.get(bridge.a))||canonical(rows.get(id))===canonical(rows.get(bridge.b)))continue;
  const p=fastScores[e.content]??0;if(p<threshold)continue;
  support.set(id,Math.max(support.get(id)||0,p));
 }
 const pool=[...support].map(([id,p])=>({id,p,source:rows.get(id).source||''})).sort((a,b)=>b.p-a.p||a.id.localeCompare(b.id)).slice(0,32);
 const chosen=[],sources=new Set(),contents=new Set();
 while(chosen.length<limit){
  const remaining=pool.filter(x=>!chosen.some(y=>y.id===x.id)&&!contents.has(canonical(rows.get(x.id))));
  if(!remaining.length)break;
  remaining.sort((a,b)=>Number(sources.has(a.source))-Number(sources.has(b.source))||b.p-a.p||a.id.localeCompare(b.id));
  const x=remaining[0],r=rows.get(x.id);chosen.push({...x,questions:[bridge.a,bridge.b].map(id=>({a:id,b:x.id,key:edgeKey(id,x.id),content:contentKey(rows.get(id),r)}))});sources.add(x.source);contents.add(canonical(r));
 }
 return chosen;
}

// Exactly one match to a common comparison listing implies different identities.
// Two nonmatches provide no information; two matches support keeping the bridge.
export function anchorOutcome(first,second){
 if(typeof first!=='boolean'||typeof second!=='boolean')throw Error('Two reviewer judgments are required.');
 return first!==second?'contrast':first?'same':'uninformative';
}
