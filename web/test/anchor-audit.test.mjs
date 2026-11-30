import {test} from 'node:test';
import assert from 'node:assert/strict';
import {comparisonAnchors,anchorOutcome} from '../src/anchor-audit-v2.js';
import {edgeKey,contentKey} from '../src/review-core.js';

test('comparison anchors use available scores, distinct content and source diversity',()=>{
 const records=[{id:'a',title:'Camera J1',source:'one'},{id:'b',title:'Camera V1',source:'one'},
  {id:'c',title:'J1 kit',source:'two'},{id:'d',title:'J1 body',source:'two'},{id:'e',title:'J1 black',source:'three'},
  {id:'f',title:'Camera J1',source:'four'},{id:'g',title:'Unrelated',source:'five'}];
 const edges=records.slice(2).map(r=>({a:'a',b:r.id,key:edgeKey('a',r.id),content:contentKey(records[0],r)}));
 const scores=Object.fromEntries(edges.map((e,i)=>[e.content,[.99,.98,.97,.999,.1][i]]));
 const args=[records,edges,scores,{a:'a',b:'b'}, {threshold:.5,limit:3}];
 const result=comparisonAnchors(...args);assert.deepEqual(result.map(x=>x.id),['c','e','d']);
 assert(result.every(x=>x.questions.length===2&&x.questions[0].b===x.questions[1].b));
 assert.deepEqual(result,comparisonAnchors(records.map(r=>({...r,entity_id:'not-used'})),...args.slice(1)));
});

test('anchor contrasts survive a common flip of both answers',()=>{
 for(const a of [false,true])for(const b of [false,true])assert.equal(anchorOutcome(a,b)==='contrast',anchorOutcome(!a,!b)==='contrast');
 assert.equal(anchorOutcome(false,false),'uninformative');assert.equal(anchorOutcome(true,true),'same');
 assert.throws(()=>anchorOutcome(undefined,true));
});
