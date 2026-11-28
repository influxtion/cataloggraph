const normalized=s=>String(s||'').normalize('NFKC').toLowerCase().split(/\s+/u).filter(Boolean).join(' ');
const tokens=s=>new Set(normalized(s).match(/[\p{L}\p{N}]+/gu)||[]);
const overlap=(a,b)=>{const n=[...a].filter(x=>b.has(x)).length;return [n/Math.max(1,new Set([...a,...b]).size),n/Math.max(1,Math.min(a.size,b.size)),Number(a.size>0&&b.size>0)];};
export function gateFeatures([a,b]){
 const [ta,tb]=[a,b].map(r=>normalized(r.title)),[wa,wb]=[tokens(ta),tokens(tb)];
 const [da,db]=[a,b].map(r=>tokens(Array.from(String(r.description||'')).slice(0,1600).join('')));
 const [ca,cb]=[wa,wb].map(w=>new Set([...w].filter(x=>/[\p{L}]/u.test(x)&&/\d/u.test(x))));
 const [na,nb]=[ta,tb].map(t=>new Set(t.match(/\d+/g)||[]));
 const [ba,bb]=[a,b].map(r=>normalized(r.brand));
 const bigrams=t=>{const c=Array.from(t);return new Set(c.slice(1).map((_,i)=>c[i]+c[i+1]));};
 return [...overlap(wa,wb),...overlap(da,db),...overlap(ca,cb),...overlap(na,nb),Number(Boolean(ba)&&ba===bb),Number(Boolean(ba&&bb)),Math.min(Array.from(ta).length,Array.from(tb).length)/Math.max(1,Array.from(ta).length,Array.from(tb).length),Math.max(overlap(wa,db)[1],overlap(wb,da)[1]),...overlap(bigrams(ta),bigrams(tb))].map(Math.fround);
}
export function gateScore(model,pair){
 const x=gateFeatures(pair);let score=model.base;
 for(const tree of model.trees){let i=0;while(!tree[i][5]){const n=tree[i];i=x[n[0]]<=n[1]?n[2]:n[3];}score+=tree[i][4];}
 return 1/(1+Math.exp(-score));
}
