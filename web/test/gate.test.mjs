import {test} from 'node:test';import assert from 'node:assert/strict';import {readFileSync} from 'node:fs';
import {gateFeatures,gateScore} from '../src/gate.js';
test('browser gate features match Python fixtures',()=>{
 const fixtures=JSON.parse(readFileSync(new URL('./gate-fixtures.json',import.meta.url),'utf8'));
 const model=JSON.parse(readFileSync(new URL('../dist/gate.json',import.meta.url),'utf8'));
 for(const fixture of fixtures){const actual=gateFeatures(fixture.pair);assert.equal(actual.length,fixture.features.length);actual.forEach((v,i)=>assert.ok(Math.abs(v-fixture.features[i])<1e-6,`Feature ${i}: ${v} vs ${fixture.features[i]}`));if(fixture.probability!==undefined)assert.ok(Math.abs(gateScore(model,fixture.pair)-fixture.probability)<1e-10);}
});
