import {test} from 'node:test';import assert from 'node:assert/strict';import {readFileSync} from 'node:fs';
import {RobertaTokenizer} from '@huggingface/transformers';
import {pairTokenIds} from '../src/model-input.js';
test('deployed tokenizer produces exactly the evaluated Python token IDs',async()=>{
 const read=p=>JSON.parse(readFileSync(new URL(p,import.meta.url),'utf8'));
 const tokenizer=new RobertaTokenizer(read('../dist/models/accurate-v2/tokenizer.json'),read('../dist/models/accurate-v2/tokenizer_config.json'));
 for(const f of read('./gate-fixtures.json')){
  assert.deepEqual(pairTokenIds(tokenizer,f.pair,160),f.token_ids);
 }
});
