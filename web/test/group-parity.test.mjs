import {test} from 'node:test';
import assert from 'node:assert/strict';
import {groups,contentKey,edgeKey} from '../src/review-core.js';
import {groups as reference} from '../bench/group-reference.mjs';
test('union-first groups preserve partitions and reject every transitive negative conflict',()=>{
 for(let seed=1;seed<=40;seed++){
  let random=seed;const next=()=>{random=(Math.imul(random,1664525)+1013904223)>>>0;return random/4294967296;};
  const records=Array.from({length:120},(_,i)=>({id:String(i),title:'Product '+i})),decisions=[];
  const add=(a,b,action)=>decisions.push({a:String(a),b:String(b),key:edgeKey(String(a),String(b)),content:contentKey(records[a],records[b]),action});
  for(let i=1;i<120;i++)if(i%12)add(i-1,i,'match');
  for(let i=0;i<200;i++){const a=Math.floor(next()*120),b=Math.floor(next()*120);if(Math.floor(a/12)!==Math.floor(b/12))add(a,b,'different');}
  decisions.sort(()=>next()-.5);
  assert.deepEqual(groups(records,decisions),reference(records,decisions));
  add(0,11,'different');assert.throws(()=>groups(records,decisions),/marked different/);assert.throws(()=>reference(records,decisions),/marked different/);
 }
});
