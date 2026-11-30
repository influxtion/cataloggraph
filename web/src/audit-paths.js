// Heavy-light decomposition turns a forest path into logarithmically many ranges.
// Range top-k updates retain counterexamples; support preserves original edge order.
export function aggregateAuditPaths({order,parent,depth,root,size,link,edges,reviewed,probability}){
 const heavy=new Map();for(const u of order){const p=parent.get(u);if(p!==null&&(!heavy.has(p)||size.get(u)>size.get(heavy.get(p))))heavy.set(p,u);}
 const children=new Map(order.map(u=>[u,[]]));for(const u of order)if(parent.get(u)!==null)children.get(parent.get(u)).push(u);
 const head=new Map(),position=new Map(),nodes=[];
 const starts=order.filter(u=>parent.get(u)===null).reverse().map(u=>[u,u]);
 while(starts.length){const [start,h]=starts.pop();for(let u=start;u!==undefined;u=heavy.get(u)){head.set(u,h);position.set(u,nodes.length);nodes.push(u);for(const v of children.get(u))if(v!==heavy.get(u))starts.push([v,v]);}}
 const ranges=(first,second)=>{let a=first,b=second;const result=[];
  while(head.get(a)!==head.get(b)){if(depth.get(head.get(a))<depth.get(head.get(b)))[a,b]=[b,a];result.push([position.get(head.get(a)),position.get(a)]);a=parent.get(head.get(a));}
  if(depth.get(a)>depth.get(b))[a,b]=[b,a];if(a!==b)result.push([position.get(a)+1,position.get(b)]);return result;
 };
 let base=1;while(base<nodes.length)base*=2;const top=new Map(),supportNodes=new Map(),supportEdges=[];
 const compare=(a,b)=>a.probability-b.probability||a.key.localeCompare(b.key);
 function addTop(index,w){const list=top.get(index)||[];list.push(w);list.sort(compare);if(list.length>3)list.pop();top.set(index,list);}
 function update(left,right,w){let l=left+base,r=right+base;while(l<=r){if(l%2)addTop(l++,w);if(!(r%2))addTop(r--,w);l=Math.floor(l/2);r=Math.floor(r/2);}}
 for(const e of edges){if(reviewed.has(e.key)||root.get(e.a)!==root.get(e.b))continue;const p=probability(e),segments=ranges(e.a,e.b),w={a:e.a,b:e.b,key:e.key,probability:p};
  for(const [l,r] of segments)update(l,r,w);
  const weight=Math.max(0,2*p-1);if(weight){const id=supportEdges.length;supportEdges.push({content:e.content,weight});
   for(const [left,right] of segments){let l=left+base,r=right+base;const put=i=>{if(!supportNodes.has(i))supportNodes.set(i,[]);supportNodes.get(i).push(id);};while(l<=r){if(l%2)put(l++);if(!(r%2))put(r--);l=Math.floor(l/2);r=Math.floor(r/2);}}
  }
 }
 const result=new Map();
 for(let p=0;p<nodes.length;p++){const u=nodes[p];if(!link.has(u))continue;const witnesses=[],supportIds=[];
  for(let index=p+base;index;index=Math.floor(index/2)){witnesses.push(...(top.get(index)||[]));for(const id of supportNodes.get(index)||[])supportIds.push(id);}
  witnesses.sort(compare);supportIds.sort((a,b)=>a-b);
  // Preserve the reference's first-crossing order, including duplicate contents.
  // Reordered floating-point sums can otherwise change tied policy decisions.
  const seen=new Set([link.get(u).content]);let support=0;
  for(const id of supportIds){const e=supportEdges[id];if(!seen.has(e.content)){seen.add(e.content);support+=e.weight;}}
  result.set(link.get(u).key,{support,witnesses:witnesses.slice(0,3)});
 }
 return result;
}
