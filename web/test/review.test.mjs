import {test} from 'node:test';
import assert from 'node:assert/strict';
import {codeBridges} from '../src/code-bridges.js';
import {rankReviewQueue,rankRefinementQueue} from '../src/review-policy.js';
import {importCSV,candidates,decide,groups,edit,exportCSV,unresolvedEdges,edgeKey,contentKey} from '../src/review-core.js';
const records=[{id:'a',title:'Dell U2412M monitor',brand:'Dell'},{id:'b',title:'Dell U2412M 24 inch',brand:'Dell'},{id:'c',title:'Dell U2414H monitor',brand:'Dell'}];
const state=()=>({records,decisions:[],revision:1});
test('coverage order uses confirmed component gain within a confidence tier',()=>{
 const rows=['a','b','c','d','e'].map(id=>({id,title:'Listing '+id}));
 const s=decide({records:rows,decisions:[],revision:0},'a','b','match');
 const edges=[[0,2],[3,4]].map(([a,b])=>({a:rows[a].id,b:rows[b].id,key:edgeKey(rows[a].id,rows[b].id),content:contentKey(rows[a],rows[b]),retrieval:1}));
 const scores={[edges[0].content]:{probability:.97},[edges[1].content]:{probability:.99}};
 assert.equal(rankReviewQueue(rows,s.decisions,edges,scores,{},.945,'score')[0].key,edges[1].key);
 assert.equal(rankReviewQueue(rows,s.decisions,edges,scores,{},.945,'coverage')[0].key,edges[0].key);
 scores[edges[0].content].probability=.8;
 assert.equal(rankReviewQueue(rows,s.decisions,edges,scores,{},.945,'coverage')[0].key,edges[1].key);
 const fast={[edges[0].content]:.6,[edges[1].content]:.99};
 assert.equal(rankRefinementQueue(rows,s.decisions,edges,{},fast,.125)[0].key,edges[0].key);
 assert.equal(rankReviewQueue(rows,s.decisions,edges,{},fast,.945,'coverage')[0].key,edges[1].key);
 assert.equal(rankRefinementQueue(rows,s.decisions,edges,{},fast,.7)[0].key,edges[1].key);
});
test('a negative review removes implied negatives across confirmed groups and an edit restores them',()=>{
 let s=decide(state(),'a','b','match');s=decide(s,'a','c','different');
 const edges=[{a:'b',b:'c',key:edgeKey('b','c')}];
 assert.equal(unresolvedEdges(s.records,s.decisions,edges).length,0);
 s=edit(s,'a',{title:'A different listing'});
 assert.equal(unresolvedEdges(s.records,s.decisions,edges).length,1);
});
test('expanded search preserves original evidence and ignores gold labels and input order',()=>{
 const rows=Array.from({length:8},(_,i)=>({id:String(i),title:'Acme P1234 camera '+i,source:'store'+i%3,entity_id:i%2}));
 const original=[{key:edgeKey('0','7'),a:'0',b:'7',retrieval:9}];
 const a=codeBridges(rows,original),b=codeBridges([...rows].reverse().map(r=>({...r,entity_id:'changed'})),original);
 assert.deepEqual(a.map(e=>e.key).sort(),b.map(e=>e.key).sort());assert.equal(a.find(e=>e.key===original[0].key).retrieval,9);
 assert.equal(new Set(a.map(e=>e.key)).size,a.length);assert(a.every(e=>e.a!==e.b));assert(a.length>original.length);assert(a.length<=rows.length*3+original.length);
 assert.deepEqual(codeBridges(rows,original,{anchors:3,maxPosting:2}),original);
});
test('Shopify variants inherit product fields; image rows do not invent listings',()=>{
 const csv='Handle,Title,Vendor,Option1 Value,Variant SKU,Body (HTML),Image Src\r\nshirt,"Shirt, cotton",Acme,Red,RED,"<p>Soft\n cotton</p>",\r\nshirt,,,Blue,BLUE,,\r\nshirt,,,,,,https://example.com/shirt.jpg';
 const result=importCSV(csv); assert.equal(result.records.length,2); assert.equal(result.skipped,1);
 assert.equal(result.records[1].title,'Shirt, cotton — Blue'); assert.equal(result.records[1].brand,'Acme');
});
test('reject malformed imports instead of silently dropping catalog rows',()=>{
 assert.throws(()=>importCSV('id,title\na,"unclosed')); assert.throws(()=>importCSV('id,title\na,Dell\na,Asus'));
 assert.throws(()=>importCSV('id,title\na,Dell,extra'));
 assert.throws(()=>importCSV('id,title\na,Dell\nb,'),/no title/);
});
test('rejects a transitive merge across an explicit different-product decision',()=>{
 let s=decide(state(),'a','c','different'); s=decide(s,'a','b','match');
 assert.throws(()=>decide(s,'b','c','match'),/marked different/);
 assert.deepEqual(groups(records,s.decisions),[['a','b'],['c']]);
});
test('editing a listing invalidates its decisions; unrelated reviews survive',()=>{
 let s=decide(state(),'a','b','match'); s=decide(s,'b','c','different');
 s=edit(s,'a',{title:'A completely different item'});
 assert.equal(s.decisions.length,1); assert.equal(groups(s.records,s.decisions).length,3);
 assert.equal(groups(records,[]).length,3);
});
test('retrieval is label blind, bounded, deterministic and finds identifier matches',()=>{
 const result=candidates(records,1); assert.ok(result.some(e=>[e.a,e.b].includes('a')&&[e.a,e.b].includes('b')));
 assert.ok(result.length<=records.length); assert.deepEqual(result,candidates(records,1));
});
test('CSV export preserves variants, escapes spreadsheet formulas and quotes',()=>{
 const s=state(); s.records=[{id:'a',title:'=HYPERLINK("bad")'}];
 assert.ok(exportCSV(s).includes("'=HYPERLINK"));
 s.records=[{id:'a',title:' \n=WEBSERVICE("bad")'}];
 assert.ok(exportCSV(s).includes("' \n=WEBSERVICE"));
});

test('confirmed transitive matches leave the queue, then reappear after an edit',()=>{
 let s=decide(state(),'a','b','match');s=decide(s,'b','c','match');
 const edges=[{a:'a',b:'c',key:edgeKey('a','c')}];
 assert.equal(unresolvedEdges(s.records,s.decisions,edges).length,0);
 s=edit(s,'b',{title:'Replacement item'});
 assert.equal(unresolvedEdges(s.records,s.decisions,edges).length,1);
});
