// Straightforward path-walking reference, before heavy-light aggregation.
// Audit confirmed merge bridges without reading benchmark identities.
import {validDecisions,groups} from '../src/review-core.js';

export function auditBridges(records,decisions,edges=[],scores={},fastScores={}){
 const current=validDecisions(records,decisions),adj=new Map(records.map(r=>[r.id,[]]));
 for(const d of current)if(d.action==='match'){adj.get(d.a).push([d.b,d]);adj.get(d.b).push([d.a,d]);}
 const parent=new Map(),depth=new Map(),root=new Map(),size=new Map(),link=new Map(),order=[];
 for(const r of records){if(parent.has(r.id))continue;parent.set(r.id,null);depth.set(r.id,0);root.set(r.id,r.id);
  const stack=[r.id];while(stack.length){const u=stack.pop();order.push(u);size.set(u,1);
   for(const [v,d] of adj.get(u)){if(v===parent.get(u))continue;if(parent.has(v))throw Error('Group audit requires a merge forest; remove redundant cyclic reviews first.');parent.set(v,u);depth.set(v,depth.get(u)+1);root.set(v,r.id);link.set(v,d);stack.push(v);}
  }
 }
 for(const u of [...order].reverse()){const p=parent.get(u);if(p!==null)size.set(p,size.get(p)+size.get(u));}
 const probability=e=>{const s=scores[e.content];return Math.max(0,Math.min(1,s&&!s.deferred?s.probability:fastScores[e.content]??.5));};
 const result=new Map();for(const [child,d] of link){const left=size.get(child),right=size.get(root.get(child))-left;
  result.set(d.key,{...d,leftSize:left,rightSize:right,relationships:left*right,probability:probability(d),witnesses:[],support:0,supportingContents:new Set()});}
 const reviewed=new Set(current.map(d=>d.key));
 // Each non-tree edge supplies counterevidence to the unique tree path it crosses.
 for(const e of edges){if(reviewed.has(e.key)||root.get(e.a)!==root.get(e.b))continue;const p=probability(e);let a=e.a,b=e.b;
  while(a!==b){if(depth.get(a)<depth.get(b))[a,b]=[b,a];const d=link.get(a),entry=result.get(d.key);entry.witnesses.push({a:e.a,b:e.b,key:e.key,probability:p});entry.witnesses.sort((x,y)=>x.probability-y.probability||x.key.localeCompare(y.key));if(entry.witnesses.length>3)entry.witnesses.pop();
   if(e.content!==d.content&&!entry.supportingContents.has(e.content)){entry.support+=Math.max(0,2*p-1);entry.supportingContents.add(e.content);}a=parent.get(a);}
 }
 for(const d of result.values()){d.disagreement=1-d.probability;d.risk=d.relationships*d.disagreement;
  d.counterevidence=d.witnesses.length?d.witnesses.reduce((s,w)=>s+1-w.probability,0)/d.witnesses.length:d.disagreement;
  d.witnessRisk=d.relationships*(d.disagreement+d.counterevidence)/2;
  d.supportRisk=d.relationships/(1+d.support);d.witnessSupport=d.supportRisk*(d.disagreement+d.counterevidence)/2;delete d.supportingContents;
 }
 return [...result.values()];
}

export function rankAudits(bridges,method='risk',excluded=new Set()){
 const value=d=>method==='score'?d.disagreement:method==='impact'?d.relationships:method==='support-risk'?d.supportRisk:method==='witness-support'?d.witnessSupport:method==='witness-risk'?d.witnessRisk:d.risk;
 return bridges.filter(d=>!excluded.has(d.key)).sort((a,b)=>value(b)-value(a)||a.key.localeCompare(b.key));
}

export function repairBridge(state,key){
 const bridges=auditBridges(state.records,state.decisions),bridge=bridges.find(d=>d.key===key);
 if(!bridge)throw Error('This merge is no longer available for repair.');
 const before=state.decisions,decisions=before.map(d=>d.key===key?{...d,action:'different',at:new Date().toISOString(),repaired:true}:d);
 groups(state.records,decisions); // Reject any contradictory result before publishing state.
 return {...state,decisions,revision:state.revision+1,repairUndo:{before,after:decisions},audits:[]};
}

export function previewRepair(state,key){
 const bridge=validDecisions(state.records,state.decisions).find(d=>d.key===key&&d.action==='match');
 if(!bridge)throw Error('This merge is no longer available for repair.');
 const partition=groups(state.records,state.decisions.filter(d=>d.key!==key)),left=partition.find(g=>g.includes(bridge.a)),right=partition.find(g=>g.includes(bridge.b));
 if(left===right)throw Error('Other confirmed paths still connect these listings. This is not a removable bridge.');
 return {left,right,relationships:left.length*right.length};
}

export function undoRepair(state){
 if(!state.repairUndo||JSON.stringify(state.decisions)!==JSON.stringify(state.repairUndo.after))throw Error('Undo this repair before making another review or editing a listing.');
 const decisions=validDecisions(state.records,state.repairUndo.before);groups(state.records,decisions);
 return {...state,decisions,revision:state.revision+1,repairUndo:null,audits:[]};
}
