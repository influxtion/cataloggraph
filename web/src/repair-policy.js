import {codes,groups} from './review-core.js';
import {rankAudits} from './group-audit.js';

export function rankRepairAudits(records,decisions,bridges,ranking,checked=new Set()){
 if(['balanced-impact','relative-impact','relative-risk'].includes(ranking)){
  const partition=groups(records,decisions),component=new Map();partition.forEach((g,i)=>g.forEach(id=>component.set(id,i)));
  const exposure=new Map();for(const key of checked){const [a,b]=JSON.parse(key);if(component.get(a)===component.get(b))exposure.set(component.get(a),(exposure.get(component.get(a))||0)+1);}
  const value=d=>{const c=component.get(d.a),n=partition[c].length;return ranking==='balanced-impact'?d.relationships/(1+(exposure.get(c)||0))**2:d.relationships/(n*(n-1)/2)*(ranking==='relative-risk'?d.disagreement:1);};
  return bridges.filter(d=>!checked.has(d.key)).sort((a,b)=>value(b)-value(a)||a.key.localeCompare(b.key));
 }
 if(ranking==='identifier-impact'){
  const rows=new Map(records.map(r=>[r.id,r])),identifiers=id=>codes(rows.get(id)).filter(x=>/^[a-z]+[0-9]/.test(x));
  const conflict=d=>{const a=identifiers(d.a),b=identifiers(d.b);return Number(a.length>0&&b.length>0&&!a.some(x=>b.includes(x)));};
  return bridges.filter(d=>!checked.has(d.key)).map(d=>({d,c:conflict(d)})).sort((a,b)=>b.c-a.c||b.d.relationships-a.d.relationships||a.d.key.localeCompare(b.d.key)).map(x=>x.d);
 }
 return rankAudits(bridges,ranking,checked);
}

// Responses must be supplied by reviewers. A positive vote halts the initial screen;
// later disagreement needs another confirmation. Never treat a score as a vote.
export function confirmationStatus(answers){
 if(!answers.length)return 'pending';
 if(answers.some(x=>typeof x!=='boolean')||answers.length>4)throw Error('Expected up to four reviewer answers.');
 if(answers[0])return 'keep';
 if(answers.length<3)return 'pending';
 const negatives=answers.filter(x=>!x).length;
 if(negatives>=3)return 'split';
 if(answers.length===3&&negatives===2)return 'pending';
 return 'keep';
}
