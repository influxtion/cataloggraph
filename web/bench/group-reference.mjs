// Frozen pre-optimization group builder.
import {validDecisions} from '../src/review-core.js';
export function groups(records, decisions) {
  const parent = new Map(records.map(r=>[r.id,r.id]));
  const find = a => { let p=a; while(parent.get(p)!==p) p=parent.get(p); return p; };
  const current = validDecisions(records,decisions);
  for (const d of current.filter(d=>d.action==='match')) {
    const a=find(d.a), b=find(d.b);
    if(a===b) continue;
    const conflict=current.some(x=>x.action==='different' && ((find(x.a)===a && find(x.b)===b)||(find(x.a)===b && find(x.b)===a)));
    if(conflict) throw new Error('This merge would join products marked different. Undo the conflicting review first.');
    parent.set(b,a);
  }
  const result=new Map();
  for(const r of records) { const id=find(r.id); if(!result.has(id)) result.set(id,[]); result.get(id).push(r.id); }
  return [...result.values()].map(x=>x.sort()).sort((a,b)=>a[0].localeCompare(b[0]));
}
