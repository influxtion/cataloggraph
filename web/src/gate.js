const normalized=s=>String(s||'').normalize('NFKC').toLowerCase().split(/\s+/u).filter(Boolean).join(' ');
const tokens=s=>new Set(normalized(s).match(/[\p{L}\p{N}]+/gu)||[]);
const overlap=(a,b)=>{let n=0;const [small,large]=a.size<=b.size?[a,b]:[b,a];for(const x of small)if(large.has(x))n++;return [n/Math.max(1,a.size+b.size-n),n/Math.max(1,Math.min(a.size,b.size)),Number(a.size>0&&b.size>0)];};
export function prepareGateRecord(r){
 const title=normalized(r.title),words=tokens(title),chars=Array.from(title);
 return {words,description:tokens(Array.from(String(r.description||'')).slice(0,1600).join('')),
  codes:new Set([...words].filter(x=>/[\p{L}]/u.test(x)&&/\d/u.test(x))),numbers:new Set(title.match(/\d+/g)||[]),
  brand:normalized(r.brand),length:chars.length,bigrams:new Set(chars.slice(1).map((_,i)=>chars[i]+chars[i+1]))};
}
export function preparedGateFeatures(a,b){return [...overlap(a.words,b.words),...overlap(a.description,b.description),...overlap(a.codes,b.codes),...overlap(a.numbers,b.numbers),Number(Boolean(a.brand)&&a.brand===b.brand),Number(Boolean(a.brand&&b.brand)),Math.min(a.length,b.length)/Math.max(1,a.length,b.length),Math.max(overlap(a.words,b.description)[1],overlap(b.words,a.description)[1]),...overlap(a.bigrams,b.bigrams)].map(Math.fround);}
export function gateFeatures([a,b]){return preparedGateFeatures(prepareGateRecord(a),prepareGateRecord(b));}
export function preparedGateScore(model,a,b){
 const x=preparedGateFeatures(a,b);let score=model.base;
 for(const tree of model.trees){let i=0;while(!tree[i][5]){const n=tree[i];i=x[n[0]]<=n[1]?n[2]:n[3];}score+=tree[i][4];}
 return 1/(1+Math.exp(-score));
}
export function gateScore(model,[a,b]){return preparedGateScore(model,prepareGateRecord(a),prepareGateRecord(b));}
