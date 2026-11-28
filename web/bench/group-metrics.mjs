// Gold labels are used only after decisions, to audit group coverage.
export function groupMetrics(records,components){
 const byId=new Map(records.map(r=>[r.id,r])),gold=new Map(),recovered={};
 for(const r of records)gold.set(r.entity_id,(gold.get(r.entity_id)||0)+1);
 for(const component of components){
  const entity=byId.get(component[0]).entity_id;
  if(component.some(id=>byId.get(id).entity_id!==entity))throw Error('Perfect-review replay created an impure group');
  recovered[entity]=(recovered[entity]||0)+component.length*(component.length-1)/2;
 }
 const duplicateEntities=[...gold].filter(([,n])=>n>1),pairs=Object.values(recovered).reduce((a,b)=>a+b,0);
 const top=Object.entries(recovered).sort((a,b)=>b[1]-a[1]);
 return {per_entity_pairs:recovered,macro_entity_pair_recall:duplicateEntities.reduce((s,[id,n])=>s+(recovered[id]||0)/(n*(n-1)/2),0)/duplicateEntities.length,
  recovered_entities:top.filter(([,n])=>n>0).length,top_entity:top[0][0],top_entity_pair_share:top[0][1]/Math.max(1,pairs)};
}
