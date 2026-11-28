import {readFile,writeFile} from 'node:fs/promises';
import {RobertaTokenizer} from '@huggingface/transformers';
import {pairTokenIds} from '../src/model-input.js';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const tokenizer=new RobertaTokenizer(await read('dist/models/accurate-v2/tokenizer.json'),await read('dist/models/accurate-v2/tokenizer_config.json'));
const data=await read('dist/audit-local-data.json'),expected=await read('../experiments/browser-wasm-v2/python-tokens.json'),report={};
for(const [split,pairs] of Object.entries(data)){
 const mismatches=[];
 for(let i=0;i<pairs.length;i++){
  const actual=pairTokenIds(tokenizer,pairs[i],160),want=expected[split][i];
  if(JSON.stringify(actual)!==JSON.stringify(want))mismatches.push({index:i,actual_length:actual.length,expected_length:want.length,first_difference:actual.findIndex((t,j)=>t!==want[j])});
 }
 report[split]={pairs:pairs.length,mismatches};console.log(split,pairs.length,mismatches.length);
}
await writeFile('../reports/full-tokenizer-audit.json',JSON.stringify(report,null,2)+'\n');
