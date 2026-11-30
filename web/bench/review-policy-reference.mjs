// Reference queue from published commit e9704c2, retained for exact parity and timing.
import {groups,unresolvedEdges} from '../src/review-core.js';

export function rankRefinementQueue(records,decisions,edges,scores={},fastScores={},gateThreshold=0){
 const size=new Map();for(const group of groups(records,decisions))for(const id of group)size.set(id,group.length);
 const value=e=>fastScores[e.content]??0;
 const gain=e=>value(e)*(size.get(e.a)||1)*(size.get(e.b)||1);
 return unresolvedEdges(records,decisions,edges).filter(e=>!scores[e.content]&&value(e)>=gateThreshold)
  .sort((a,b)=>gain(b)-gain(a)||value(b)-value(a)||b.retrieval-a.retrieval||a.key.localeCompare(b.key));
}

export function rankReviewQueue(records,decisions,edges,scores={},fastScores={},threshold=.5,mode='score'){
 const size=new Map();for(const group of groups(records,decisions))for(const id of group)size.set(id,group.length);
 const priority=e=>scores[e.content]?(scores[e.content].probability>=threshold?2:0):1;
 const value=e=>scores[e.content]?.probability??fastScores[e.content]??-1;
 const bucket=e=>Math.min(19,Math.floor(value(e)*20));
 const impact=e=>(size.get(e.a)||1)*(size.get(e.b)||1);
 return unresolvedEdges(records,decisions,edges).sort((a,b)=>priority(b)-priority(a)||
  (mode==='coverage'?(bucket(b)-bucket(a)||impact(b)-impact(a)):0)||value(b)-value(a)||b.retrieval-a.retrieval||a.key.localeCompare(b.key));
}
