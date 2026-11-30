import {test} from 'node:test';
import assert from 'node:assert/strict';
import * as before from '../bench/review-policy-reference.mjs';
import * as after from '../src/review-policy.js';
import {decide,edgeKey,contentKey} from '../src/review-core.js';
test('optimized queues preserve complete original ordering across scores, ties and constraints',()=>{
 const records=Array.from({length:40},(_,i)=>({id:String(i),title:'Acme product '+i,description:'Repeated description '.repeat(i%5)}));
 const edges=[];for(let a=0;a<40;a++)for(let b=a+1;b<40;b++)edges.push({a:String(a),b:String(b),key:edgeKey(String(a),String(b)),content:contentKey(records[a],records[b]),retrieval:(a*b)%7});
 for(let seed=0;seed<6;seed++){
  let s={records,decisions:[],revision:0};for(let i=0;i<12;i+=2)s=decide(s,String(i),String(i+1),'match');s=decide(s,'0','2','different');
  const fast={},scores={};edges.forEach((e,i)=>{fast[e.content]=((i*17+seed*31)%21)/20;if((i+seed)%3===0)scores[e.content]={probability:((i*11+seed*7)%21)/20};});
  for(const mode of ['score','coverage'])assert.deepEqual(after.rankReviewQueue(records,s.decisions,edges,scores,fast,.945,mode),before.rankReviewQueue(records,s.decisions,edges,scores,fast,.945,mode));
  assert.deepEqual(after.rankRefinementQueue(records,s.decisions,edges,scores,fast,.125),before.rankRefinementQueue(records,s.decisions,edges,scores,fast,.125));
 }
});
