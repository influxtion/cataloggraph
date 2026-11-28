export function modelText(r) { return Array.from(['title','brand','description'].map(k=>String(r[k]||'')).join(' ')).slice(0,1600).join(''); }
export function compareRecords(a,b) {
  for(const k of ['title','brand','description']) {
    const x=Array.from(String(a[k]||'')),y=Array.from(String(b[k]||''));
    for(let i=0;i<Math.min(x.length,y.length);i++)if(x[i]!==y[i])return x[i].codePointAt(0)-y[i].codePointAt(0);
    if(x.length!==y.length)return x.length-y.length;
  }
  return 0;
}
export function pairTokenIds(tokenizer,pair,maxLength=160){
  const [a,b]=[...pair].sort(compareRecords).map(r=>tokenizer.encode(modelText(r),{add_special_tokens:false}));
  // Transformers.js truncates the concatenated pair. Training used HF's
  // longest_first truncation, which preserves evidence from both products.
  while(a.length+b.length>maxLength-4){if(a.length>b.length)a.pop();else b.pop();}
  return [0,...a,2,2,...b,2];
}
