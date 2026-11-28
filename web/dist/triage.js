import {prepareGateRecord,preparedGateScore} from './gate.js';
export function rankCheap(records,edges,model,progress=()=>{}){
 // This cache belongs to one immutable ranking snapshot; edits start a new pass.
 const byId=new Map(records.map(r=>[r.id,prepareGateRecord(r)])),scores=[];
 for(let i=0;i<edges.length;i++){
  const e=edges[i];scores.push([e.key,preparedGateScore(model,byId.get(e.a),byId.get(e.b))]);
  if((i+1)%250===0||i+1===edges.length)progress(i+1);
 }
 return scores;
}
