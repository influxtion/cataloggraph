import {test} from 'node:test';
import assert from 'node:assert/strict';
import {decide,groups,edgeKey,contentKey,edit} from '../src/review-core.js';
import {auditBridges,rankAudits,repairBridge,undoRepair,previewRepair} from '../src/group-audit.js';
const records=['a','b','c','d','e'].map(id=>({id,title:'Product '+id}));
function fixture(){let s={records,decisions:[],revision:0};for(const [a,b] of [['a','b'],['b','c'],['c','d'],['d','e']])s=decide(s,a,b,'match');return s;}
test('bridge cuts predict exact pair loss and repair preserves unrelated reviews',()=>{
 const s=fixture(),b=auditBridges(records,s.decisions);assert.deepEqual(b.map(x=>x.relationships),[4,6,6,4]);
 const next=repairBridge(s,edgeKey('b','c'));assert.deepEqual(groups(records,next.decisions),[['a','b'],['c','d','e']]);
 assert.deepEqual(previewRepair(s,edgeKey('b','c')),{left:['a','b'],right:['c','d','e'],relationships:6});
 assert.equal(next.decisions.length,s.decisions.length);assert.equal(next.decisions.filter(x=>x.action==='different').length,1);
 assert.deepEqual(undoRepair(next).decisions,s.decisions);
 assert.throws(()=>undoRepair(edit(next,'a',{title:'Changed'})),/before/);
});
test('counterevidence is attached only to bridges on the witness path and ignores gold labels',()=>{
 const s=fixture(),e={a:'a',b:'c',key:edgeKey('a','c'),content:contentKey(records[0],records[2])};
 const scores={[e.content]:{probability:.01}},b=auditBridges(records,s.decisions,[e],scores,{});
 assert.deepEqual(b.map(x=>x.witnesses.length),[1,1,0,0]);
 assert.deepEqual(b,auditBridges(records.map(r=>({...r,entity_id:'arbitrary'})),s.decisions,[e],scores,{}));
 assert.equal(rankAudits(b,'witness-risk')[0].key,edgeKey('b','c'));
 assert(!rankAudits(b,'risk',new Set([b[0].key])).some(x=>x.key===b[0].key));
});
test('cyclic merge evidence is rejected instead of claiming a single edge can split it',()=>{
 const s=decide(fixture(),'a','e','match');assert.throws(()=>auditBridges(records,s.decisions),/forest/);
});
test('support counts distinct pair contents, excludes own evidence and is order invariant',()=>{
 const s=fixture(),own=s.decisions[1],e={a:'a',b:'d',key:edgeKey('a','d'),content:'unique content'},copy={a:'a',b:'e',key:edgeKey('a','e'),content:'unique content'},duplicate={a:'b',b:'e',key:edgeKey('b','e'),content:own.content};
 const scores={'unique content':{probability:.9},[own.content]:{probability:.99}},edges=[e,copy,duplicate];
 const a=auditBridges(records,s.decisions,edges,scores,{}),b=auditBridges([...records].reverse(),[...s.decisions].reverse(),[...edges].reverse(),scores,{});
 assert(Math.abs(a.find(d=>d.key===own.key).support-.8)<1e-10);
 assert.deepEqual(rankAudits(a,'support-risk').map(d=>d.key),rankAudits(b,'support-risk').map(d=>d.key));
});
