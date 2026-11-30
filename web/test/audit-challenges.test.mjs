import {test} from 'node:test';
import assert from 'node:assert/strict';
import {decide,edgeKey} from '../src/review-core.js';
import {auditChallenges} from '../src/audit-challenges-v2.js';
import {auditChallenges as threeChallenges} from '../src/audit-challenges-v3.js';
import {confirmationStatus,rankRepairAudits} from '../src/repair-policy.js';

test('alternative questions cross target bridge with disjoint side paths',()=>{
 const records=['a','b','c','d','e','f'].map((id,i)=>({id,title:'Product '+id,source:'source'+i}));
 let s={records,decisions:[],revision:0};for(const pair of [['a','b'],['a','c'],['a','d'],['b','e'],['b','f']])s=decide(s,...pair,'match');
 const bridge=s.decisions.find(d=>d.key===edgeKey('a','b')),q=auditChallenges(records,s.decisions,bridge);
 assert.equal(q.length,3);assert.equal(q[2].key,bridge.key);assert(!q[0].original&&!q[1].original);
 assert(!q[0].path.some(e=>q[1].path.includes(e)));assert.equal(new Set(q.map(x=>x.content)).size,3);
 for(const p of q){assert(['a','c','d'].includes(p.a));assert(['b','e','f'].includes(p.b));}
 assert.deepEqual(q,auditChallenges(records.map(r=>({...r,entity_id:Math.random()})),s.decisions,bridge));
});

test('single available side path falls back to original question first',()=>{
 const records=['a','b','c'].map(id=>({id,title:id,source:id}));let s={records,decisions:[],revision:0};
 s=decide(s,'a','b','match');s=decide(s,'b','c','match');
 const q=auditChallenges(records,s.decisions,s.decisions[0]);assert.equal(q[0].key,s.decisions[0].key);assert.equal(q[2].key,s.decisions[0].key);
});

test('duplicate contents do not masquerade as independent questions',()=>{
 const records=['a','b','c','d'].map(id=>({id,title:'Same content',source:id}));let s={records,decisions:[],revision:0};
 for(const id of ['b','c','d'])s=decide(s,'a',id,'match');
 const q=auditChallenges(records,s.decisions,s.decisions[0]);assert(q.every(x=>x.original));
});

test('three alternative paths share only the audited bridge',()=>{
 const records=['a','b','c','d','e'].map(id=>({id,title:id,source:id}));let s={records,decisions:[],revision:0};
 for(const id of ['b','c','d','e'])s=decide(s,'a',id,'match');
 const q=threeChallenges(records,s.decisions,s.decisions[0]);assert(q.every(x=>!x.original));
 for(let i=0;i<3;i++)for(let j=i+1;j<3;j++)assert(!q[i].path.some(e=>q[j].path.includes(e)));
});

test('split-vote audits require a fourth confirming judgment',()=>{
 assert.equal(confirmationStatus([]),'pending');assert.equal(confirmationStatus([true]),'keep');
 assert.equal(confirmationStatus([false]),'pending');assert.equal(confirmationStatus([false,false,false]),'split');
 assert.equal(confirmationStatus([false,true,false]),'pending');assert.equal(confirmationStatus([false,true,false,false]),'split');
 assert.equal(confirmationStatus([false,true,false,true]),'keep');assert.equal(confirmationStatus([false,true,true]),'keep');
 assert.throws(()=>confirmationStatus(['different']));
});

test('identifier audit prioritizes explicit code conflicts without changing decisions',()=>{
 const records=[{id:'a',title:'Nikon J1'},{id:'b',title:'Nikon V1'},{id:'c',title:'Nikon J1'}];
 const bridges=[{a:'a',b:'c',key:edgeKey('a','c'),relationships:100},{a:'a',b:'b',key:edgeKey('a','b'),relationships:1}];
 assert.equal(rankRepairAudits(records,[],bridges,'identifier-impact')[0].b,'b');
 assert.equal(rankRepairAudits(records,[],bridges,'identifier-impact',new Set([bridges[1].key]))[0].b,'c');
});
