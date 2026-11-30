import {groups,unresolvedEdges} from './review-core.js';

export function rankRefinementQueue(records,decisions,edges,scores={},fastScores={},gateThreshold=0){
 const partition=groups(records,decisions),size=new Map();for(const group of partition)for(const id of group)size.set(id,group.length);
 return unresolvedEdges(records,decisions,edges,partition).filter(e=>!scores[e.content]&&(fastScores[e.content]??0)>=gateThreshold)
  .map(e=>({e,value:fastScores[e.content]??0,gain:(fastScores[e.content]??0)*(size.get(e.a)||1)*(size.get(e.b)||1)}))
  .sort((a,b)=>b.gain-a.gain||b.value-a.value||b.e.retrieval-a.e.retrieval||a.e.key.localeCompare(b.e.key)).map(x=>x.e);
}

export function rankReviewQueue(records,decisions,edges,scores={},fastScores={},threshold=.5,mode='score'){
 const partition=groups(records,decisions),size=new Map();for(const group of partition)for(const id of group)size.set(id,group.length);
 return unresolvedEdges(records,decisions,edges,partition).map(e=>{const s=scores[e.content],value=s?.probability??fastScores[e.content]??-1;
  return {e,value,priority:s?(s.probability>=threshold?2:0):1,bucket:Math.min(19,Math.floor(value*20)),impact:(size.get(e.a)||1)*(size.get(e.b)||1)};})
  .sort((a,b)=>b.priority-a.priority||(mode==='coverage'?(b.bucket-a.bucket||b.impact-a.impact):0)||b.value-a.value||b.e.retrieval-a.e.retrieval||a.e.key.localeCompare(b.e.key)).map(x=>x.e);
}
