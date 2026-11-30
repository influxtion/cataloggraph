import {test} from 'node:test';
import assert from 'node:assert/strict';
import {auditBridges,rankAudits} from '../src/group-audit.js';
import {auditBridges as reference} from '../bench/group-audit-reference.mjs';
import {edgeKey,contentKey} from '../src/review-core.js';
test('heavy-light aggregation agrees with direct paths on random forests and duplicate evidence',()=>{
 for(let seed=1;seed<=12;seed++){
  let random=seed;const next=()=>{random=(Math.imul(random,1664525)+1013904223)>>>0;return random/4294967296;};
  const records=Array.from({length:80},(_,i)=>({id:String(i),title:'Listing '+i})),decisions=[],edges=[],scores={};
  const edge=(a,b)=>({a:String(a),b:String(b),key:edgeKey(String(a),String(b)),content:contentKey(records[a],records[b])});
  for(let i=1;i<80;i++){if(i%20===0)continue;const start=Math.floor(i/20)*20,p=start+Math.floor(next()*(i-start)),e=edge(p,i);decisions.push({...e,action:'match'});scores[e.content]={probability:next()};}
  for(let i=0;i<400;i++){const a=Math.floor(next()*80),b=Math.floor(next()*80);if(a===b)continue;const e=edge(a,b);if(edges.some(x=>x.key===e.key))continue;if(i%7===0)e.content='duplicate-'+i%3;scores[e.content]={probability:next()};edges.push(e);}
  const a=auditBridges(records,decisions,edges,scores),b=reference(records,decisions,edges,scores);assert.equal(a.length,b.length);
  for(const d of a){const r=b.find(x=>x.key===d.key);assert.equal(d.relationships,r.relationships);assert.deepEqual(d.witnesses,r.witnesses);assert(Math.abs(d.support-r.support)<1e-10);assert(Math.abs(d.supportRisk-r.supportRisk)<1e-8);}
  assert.deepEqual(rankAudits(a,'support-risk').map(d=>d.key),rankAudits(b,'support-risk').map(d=>d.key));
 }
});
