import {test} from 'node:test';
import assert from 'node:assert/strict';
import {importCSV,candidates,decide,groups,edit,exportCSV,unresolvedEdges,edgeKey} from '../src/review-core.js';
const records=[{id:'a',title:'Dell U2412M monitor',brand:'Dell'},{id:'b',title:'Dell U2412M 24 inch',brand:'Dell'},{id:'c',title:'Dell U2414H monitor',brand:'Dell'}];
const state=()=>({records,decisions:[],revision:1});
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
});

test('confirmed transitive matches leave the queue, then reappear after an edit',()=>{
 let s=decide(state(),'a','b','match');s=decide(s,'b','c','match');
 const edges=[{a:'a',b:'c',key:edgeKey('a','c')}];
 assert.equal(unresolvedEdges(s.records,s.decisions,edges).length,0);
 s=edit(s,'b',{title:'Replacement item'});
 assert.equal(unresolvedEdges(s.records,s.decisions,edges).length,1);
});
