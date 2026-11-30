import {test} from 'node:test';
import assert from 'node:assert/strict';
import {decide} from '../src/review-core.js';
import {vetoPlan,vetoStatus} from '../src/veto-audit.js';

test('a supporting answer vetoes a cut even after two negative answers',()=>{
 assert.equal(vetoStatus([false,false,true],3),'keep');
 assert.equal(vetoStatus([false,true],3),'keep');
 assert.equal(vetoStatus([false,false],3),'pending');
 assert.equal(vetoStatus([false,false,false],3),'split');
 assert.throws(()=>vetoStatus([false,'different'],3));
});

test('strict plans never mix insufficient alternatives with repeated questions',()=>{
 const records=['a','b','c','d','e'].map(id=>({id,title:id,source:id}));
 let s={records,decisions:[],revision:0};
 for(const id of ['b','c'])s=decide(s,'a',id,'match');
 const bridge=s.decisions[0];
 assert(vetoPlan(records,s.decisions,bridge,'strict3').every(q=>q.key===bridge.key));
 for(const id of ['d','e'])s=decide(s,'a',id,'match');
 const q=vetoPlan(records,s.decisions,bridge,'strict4');
 assert.equal(q.length,4);assert(q.slice(0,3).every(x=>x.key!==bridge.key));assert.equal(q[3].key,bridge.key);
 assert.equal(new Set(q.map(x=>x.content)).size,4);
});
