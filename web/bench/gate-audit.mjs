import {readFile,writeFile} from 'node:fs/promises';
import {gateScore} from '../src/gate.js';
const read=async p=>JSON.parse(await readFile(p,'utf8'));
const data=await read('dist/audit-local-data.json'),expected=await read('../experiments/browser-wasm-v2/native-gate.json'),model=await read('dist/gate.json'),report={};
for(const [split,pairs] of Object.entries(data)){
 const actual=pairs.map(p=>gateScore(model,p));
 const errors=actual.map((p,i)=>Math.abs(p-expected[split][i]));
 report[split]={pairs:pairs.length,max_absolute_error:Math.max(...errors),score_mismatches:errors.map((v,i)=>v>1e-10?i:-1).filter(i=>i>=0),gate_decision_mismatches:actual.filter((p,i)=>(p>=model.threshold)!==(expected[split][i]>=model.threshold)).length};
 console.log(split,JSON.stringify(report[split]));
}
await writeFile('../reports/full-gate-audit.json',JSON.stringify(report,null,2)+'\n');
