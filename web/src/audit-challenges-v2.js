// Alternative questions near a confirmed bridge. No benchmark labels or hidden scores.
import {contentKey,edgeKey,validDecisions} from './review-core.js';

export function auditChallenges(records,decisions,bridge,limit=3){
 const rows=new Map(records.map(r=>[r.id,r])),adj=new Map(records.map(r=>[r.id,[]]));
 for(const d of validDecisions(records,decisions))if(d.action==='match'&&d.key!==bridge.key){adj.get(d.a).push(d.b);adj.get(d.b).push(d.a);}
 function near(start){const found=[{id:start,distance:0,path:[]}],seen=new Set([start]);for(let i=0;i<found.length;i++){
  const u=found[i];if(u.distance===2)continue;
  for(const v of [...adj.get(u.id)].sort())if(!seen.has(v)){seen.add(v);found.push({id:v,distance:u.distance+1,path:[...u.path,edgeKey(u.id,v)]});}
 }return found.sort((a,b)=>a.distance-b.distance||a.id.localeCompare(b.id)).slice(0,24);}
 const left=near(bridge.a),right=near(bridge.b),pool=[];
 for(const a of left)for(const b of right){const key=edgeKey(a.id,b.id);pool.push({a:a.id,b:b.id,key,content:contentKey(rows.get(a.id),rows.get(b.id)),sourceKey:edgeKey(rows.get(a.id).source||'',rows.get(b.id).source||''),distance:a.distance+b.distance,original:key===bridge.key,path:[...a.path,...b.path]});}
 const chosen=[],contents=new Set([bridge.content]),sources=new Set([edgeKey(rows.get(bridge.a).source||'',rows.get(bridge.b).source||'')]),ids=new Set([bridge.a,bridge.b]),usedPaths=new Set();
 while(chosen.length<Math.min(2,limit)){
  const candidates=pool.filter(p=>!contents.has(p.content)&&!p.path.some(e=>usedPaths.has(e)));if(!candidates.length)break;
  candidates.sort((a,b)=>Number(sources.has(a.sourceKey))-Number(sources.has(b.sourceKey))||a.distance-b.distance||(Number(ids.has(a.a))+Number(ids.has(a.b)))-(Number(ids.has(b.a))+Number(ids.has(b.b)))||a.key.localeCompare(b.key));
  const p=candidates[0];chosen.push(p);contents.add(p.content);sources.add(p.sourceKey);ids.add(p.a);ids.add(p.b);p.path.forEach(e=>usedPaths.add(e));
 }
 const original=pool.find(p=>p.original);if(chosen.length<2)chosen.unshift(original);while(chosen.length<limit)chosen.push(original);
 return chosen;
}
