// Experimental blocking supplement. Uses title text and source only, never labels.
import {codes,edgeKey} from './review-core.js';
export function codeBridges(records,existing,{anchors=3,maxPosting=512}={}){
 const postings=new Map(),result=new Map(existing.map(e=>[e.key,e]));
 for(const record of records)for(const token of codes(record)){
  if(token.length<3)continue;
  if(!postings.has(token))postings.set(token,[]);postings.get(token).push(record);
 }
 for(const rows of postings.values()){
  if(rows.length<2||rows.length>maxPosting)continue;
  rows.sort((a,b)=>a.id<b.id?-1:a.id>b.id?1:0);
  const chosen=[],sources=new Set();
  for(const row of rows)if(!sources.has(row.source)){chosen.push(row);sources.add(row.source);if(chosen.length===anchors)break;}
  for(const row of rows){if(chosen.length===anchors)break;if(!chosen.includes(row))chosen.push(row);}
  for(const row of rows)for(const anchor of chosen){
   if(row.id===anchor.id)continue;
   const key=edgeKey(row.id,anchor.id);
   if(!result.has(key))result.set(key,{key,a:row.id,b:anchor.id,retrieval:0,origin:'code-bridge'});
  }
 }
 return [...result.values()];
}
