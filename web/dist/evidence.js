const $=id=>document.getElementById(id),pct=n=>(n*100).toFixed(2)+'%';
const read=async name=>{const response=await fetch('./evidence-data/'+name+'.json');if(!response.ok)throw Error('Report unavailable: '+name);return response.json();};
function row(target,values,emphasis=false){const tr=document.createElement('tr');if(emphasis)tr.className='emphasis';for(const value of values){const td=document.createElement('td');td.textContent=value;tr.append(td);}target.append(tr);}
try{
 const [original,browser,transfer,runtime,quick,connectivity,portable,progressive,impact,expanded,dedupe]=await Promise.all(['unseen-test','browser-wasm-v2','transfer-review','browser-runtime','quick-ranking-scale','transfer-connectivity','portable-classifier','progressive-review','impact-refinement','expanded-adaptive','dedupe-comparison'].map(read));
 const methods=original.pair.methods;
 const feature=Object.entries(methods).filter(([name])=>['logistic','gbdt'].includes(name)).sort((a,b)=>b[1].f1-a[1].f1)[0];
 for(const [label,m,calls,emphasis] of [['Original GBDT baseline',feature[1],0,false],['Dedupe · validation-selected '+dedupe.selected,dedupe.test[dedupe.selected],0,false],['Portable fast classifier',portable.test,0,false],['RoBERTa · native FP32',methods.cross,4500,false],['RoBERTa · browser INT8',browser.full,4500,false],['RoBERTa + filter · browser INT8',browser.gated,browser.neural_calls,true]])row($('matching'),[label,pct(m.f1),pct(m.precision),pct(m.recall),calls.toLocaleString()],emphasis);
 function renderReview(){const category=$('category').value,budget=Number($('budget').value),data=transfer.categories[category];$('review-bars').replaceChildren();for(const [key,label] of [['bm25','BM25'],['model_code','Model code'],['cheap','Fast classifier'],['cascade','Neural cascade']]){const point=data.rankers[key].review_curve.find(p=>p.reviews===budget);const r=document.createElement('div');r.className='review-row';const name=document.createElement('span');name.textContent=label;const track=document.createElement('div');track.className='bar-track';const bar=document.createElement('div');bar.className='bar-fill';bar.style.width=(point.useful_merges/budget*100)+'%';track.append(bar);const value=document.createElement('strong');value.className='review-value';value.textContent=point.useful_merges+' / '+budget;r.append(name,track,value);$('review-bars').append(r);}const ceiling=connectivity.categories[category];$('review-context').textContent=`${data.candidate_pairs.toLocaleString()} candidate pairs. Even with perfect decisions on every candidate, this graph can recover at most ${pct(ceiling.oracle_pair_recall)} of all same-product pairs through transitivity. At the selected budget, neural-ranked confirmed groups recover ${pct(data.rankers.cascade.review_curve.find(p=>p.reviews===budget).all_pair_recall)} of all same-product pairs.`;}
 $('category').onchange=renderReview;$('budget').onchange=renderReview;renderReview();
 function renderGraph(){
  const category=$('graph-category').value,budget=Number($('graph-budget').value),wide=$('graph-search').value==='expanded',base=wide?expanded.categories[category]:progressive.categories[category],target=wide?base.targeted:impact.categories[category];
  const point=result=>result.curve.find(p=>p.reviews===budget);
  const methods=[['Fast classifier + group coverage',point(base['cheap-coverage'])],...(!wide?[['Progressive neural · score order',point(base['progressive-score'])]]:[]),['Progressive neural · coverage order',point(base['progressive-coverage'])],['Targeted neural + group coverage',point(target)],...(!wide?[['Full neural + group coverage',point(base['full-coverage'])]]:[])];
  $('graph-results').replaceChildren();for(const [label,p] of methods)row($('graph-results'),[label,p.implied_positive_pairs.toLocaleString(),p.correct_reviews+' / '+budget,p.neural_calls.toLocaleString(),p.nontrivial_groups],label.startsWith('Targeted'));
  const t=point(target),b=point(base['progressive-coverage']);$('graph-gain').textContent=(t.implied_positive_pairs/b.implied_positive_pairs).toFixed(2)+'×';$('graph-pairs').textContent=t.implied_positive_pairs.toLocaleString();$('graph-calls').textContent=t.neural_calls.toLocaleString();
  $('graph-context').textContent=`At ${budget} reviews, targeted refinement recovers ${pct(t.all_pair_recall)} of all true same-product pairs in this catalog. A confirmed group of n listings implies n(n−1)/2 relationships; these counts can grow much faster than the number of reviewed merges. ${wide?'Expanded code-bridge search failed the fixed recommendation rule: camera macro recall and notebook review quality declined. Standard search remains recommended.':'This comparison uses the standard candidate pool. The full-neural reference scores all candidates before reviews and uses a much larger inference budget.'}`;
  if(budget===512){const a=target.coverage_audit,other=base['progressive-coverage'].coverage_audit,id=a.top_entity;$('graph-context').textContent+=` The largest contributing product accounts for ${pct(a.top_entity_pair_share)} of targeted coverage. Removing that same product from both policies' final metrics leaves ${(t.implied_positive_pairs-a.per_entity_pairs[id]).toLocaleString()} versus ${(b.implied_positive_pairs-(other.per_entity_pairs[id]||0)).toLocaleString()} relationships. Equal-weight entity recall is ${pct(a.macro_entity_pair_recall)} versus ${pct(other.macro_entity_pair_recall)}.`;}
 }
 $('graph-search').onchange=renderGraph;$('graph-category').onchange=renderGraph;$('graph-budget').onchange=renderGraph;renderGraph();
 // The benchmark file's schema is checked by the publishing script.
 const large=quick.results.find(r=>r.listings===5000);$('quick-time').textContent=(large.median_milliseconds/1000).toFixed(2)+' s';$('native-speed').textContent=runtime.speedup.toFixed(2)+'×';$('runtime-context').textContent=`The filter saves ${pct(browser.calls_saved_fraction)} of neural calls in the browser test. The CPU timing comparison includes ${runtime.repetitions} repetitions per pipeline and uses the same ${runtime.sample_pairs} pairs.`;
 $('load-status').textContent='Reports loaded from the version deployed with this page.';
}catch(error){$('load-status').textContent=error.message+' — full reports remain available in the repository.';}
try{const manifest=await read('manifest');if(manifest.controlledAvailable){const c=await read('controlled-neural');for(const [name,label] of [['roberta','RoBERTa'],['ditto','Ditto MixDA adaptation'],['identifier','Identifier evidence']]){const m=c.methods[name];row($('controlled'),[label,pct(m.mean_f1),(m.sd_f1*100).toFixed(2)+' pts',m.seeds.join(', ')]);}const chosen=c.ensembles[c.ensemble_selection];$('ensemble-context').textContent=`Validation selected the ${c.selection} checkpoint, which reaches ${pct(c.trials[c.selection].f1)} test F1. The validation-selected ${c.ensemble_selection} ensemble reaches ${pct(chosen.f1)} test F1 using ${chosen.model_count} model passes. These research models are separate from the deployed browser release and its runtime measurements.`;$('controlled-section').hidden=false;}
 if(manifest.runtimeAvailable){const r=await read('runtime-ablation');$('native-speed').textContent=r.combined_speedup.toFixed(2)+'×';for(const [key,label] of [['pytorch_fp32','PyTorch FP32 · batch 16'],['onnx_fp32','ONNX FP32 · batch 1'],['onnx_int8','ONNX INT8 · batch 1'],['onnx_int8_gate','ONNX INT8 + filter · batch 1']])row($('runtime-results'),[label,r.median_seconds[key].toFixed(3)+' s'],key==='onnx_int8_gate');$('runtime-ablation-context').textContent=`With the same ONNX backend and batch size, quantization provides ${r.quantization_speedup_same_backend.toFixed(2)}× speedup and filtering provides another ${r.gate_speedup_same_model.toFixed(2)}×. The complete PyTorch comparison also changes batching. Measured after the controlled GPU experiments finished.`;$('runtime-details').hidden=false;}
}catch(error){$('load-status').textContent+=' Additional experiment report unavailable: '+error.message;}

try{
 const repair=await read('repair-study');
 function renderRepair(){
  const category=$('repair-category').value,c=repair.categories[category];$('repair-results').replaceChildren();
  for(const [method,label] of [['random','Random'],['score','Pair score'],['impact','Split impact'],['support-risk','Limited support · selected']]){const m=c.methods[method];row($('repair-results'),[label,m.false_pairs.toLocaleString(),pct(m.true_retention),pct(m.pair_precision)],method===repair.selected);}
  const m=c.methods[repair.selected];$('repair-context').textContent=`Before auditing: ${c.initial_false_pairs.toLocaleString()} false relationships. The fixed selected policy removes ${pct(m.false_pair_reduction_from_initial)} while retaining ${pct(m.true_retention)} of true relationships. ${category==='notebook'?'Paired intervals support improvement over random and score-only audits, but not over impact-only.':'Paired intervals do not establish improvement over random or score-only audits; one large error dominates the aggregate gain.'}`;
 }
 $('repair-category').onchange=renderRepair;renderRepair();
}catch(error){$('load-status').textContent+=' Repair report unavailable: '+error.message;}

try{
 const manifest=await read('manifest');
 if(manifest.correlatedAvailable){
  const study=await read('repair-correlated-study');
  function renderCorrelated(){
   const mode=$('correlated-mode').value,posthoc=$('correlated-baseline').value==='posthoc';
   $('correlated-results').replaceChildren();$('correlated-baseline').disabled=mode==='entity-shared';
   if(mode==='entity-shared'){
    for(const category of ['camera','notebook','monitor']){const v=study.identity_stress.categories[category];row($('correlated-results'),[category[0].toUpperCase()+category.slice(1),v.baseline.false_pairs.toLocaleString(),v.candidate.false_pairs.toLocaleString(),pct(v.candidate.true_retention),'Descriptive · 5 seeds']);}
    $('correlated-selection').textContent='The same frozen baseline and candidate, with misconceptions shared across every alias and source of a product-identity pair.';
    $('correlated-context').textContent='Changing listing pairs does not resolve an error that follows the underlying identities. This negative control tests that limitation; five seeds per domain are insufficient for a superiority claim.';
    $('correlated-promotion').textContent='This separately registered diagnostic does not alter the primary promotion rule. It prevents interpreting gains on other mechanisms as general robustness to all shared misconceptions.';return;
   }
   for(const category of ['camera','notebook','monitor']){
    const key=category+'/'+mode,v=(posthoc?study.posthoc_strongest_baseline_by_cell:study.by_cell)[key];
    row($('correlated-results'),[category[0].toUpperCase()+category.slice(1),v.baseline_false_pairs.toLocaleString(),v.candidate_false_pairs.toLocaleString(),pct(v.candidate_true_retention),v.paired_sum_ci95.map(x=>x.toLocaleString(undefined,{maximumFractionDigits:1})).join(' to ')]);
   }
   $('correlated-selection').textContent='Frozen candidate: '+study.selection.candidate+'. '+(posthoc?'Each row uses the lowest-error eligible direct baseline on that evaluation cell. This is a demanding post-hoc comparison, not a deployable selection.':'Frozen baseline: '+study.selection.baseline+'. Both were selected before evaluation.');
   const replication=study.prior_policy_replication[mode];
   $('veto-replication').textContent=`Secondary replication of the previous method against direct confirmation: ${replication.baseline_false_pairs.toLocaleString()} versus ${replication.candidate_false_pairs.toLocaleString()} false relationships; ${pct(replication.candidate_true_retention)} true-pair retention. Holm-adjusted p across the three secondary conditions: ${replication.secondary_holm_p.toFixed(4)}. This compares the previous method, not the new conservative rule.`;
   const v=study.by_noise[mode];
   $('correlated-context').textContent=posthoc?'The full report names each per-cell baseline. Intervals here are descriptive because this comparator was selected using test outcomes.':`Across the three catalogs, the fixed baseline leaves ${v.baseline_false_pairs.toLocaleString()} false pairs and the candidate leaves ${v.candidate_false_pairs.toLocaleString()}. The paired 95% interval for fewer false pairs is ${v.paired_sum_ci95.map(x=>x.toLocaleString(undefined,{maximumFractionDigits:1})).join(' to ')}. Holm-adjusted one-sided p: ${v.holm_p.toFixed(4)}. Intervals reflect simulation seeds, not new merchants.`;
   $('correlated-promotion').textContent=study.promoted?'The predeclared cross-domain promotion rule passed.':'The predeclared cross-domain promotion rule did not pass. The alternative-pair policy remains experimental; the live default has not been changed.';
  }
  $('correlated-mode').onchange=renderCorrelated;$('correlated-baseline').onchange=renderCorrelated;renderCorrelated();$('correlated-section').hidden=false;
 }
}catch(error){$('load-status').textContent+=' Correlated-review report unavailable: '+error.message;}

try {
 const manifest=await read('manifest');
 if(manifest.vetoAvailable){
  const study=await read('repair-veto-study');$('veto-section').hidden=false;
  $('veto-selection').textContent=`Frozen candidate: ${study.selection.candidate}. Strongest development baseline: ${study.selection.baseline}.`;
  function renderVeto(){
   const mode=$('veto-mode').value;$('veto-results').replaceChildren();
   for(const category of ['camera','notebook','monitor']){
    const v=study.by_cell[category+'/'+mode];
    row($('veto-results'),[category[0].toUpperCase()+category.slice(1),v.baseline_false_pairs.toLocaleString(),v.candidate_false_pairs.toLocaleString(),pct(v.baseline_worst_seed_retention),pct(v.candidate_worst_seed_retention)]);
   }
   const replication=study.prior_policy_replication[mode];
   $('veto-replication').textContent=`Secondary replication of the previous method against direct confirmation: ${replication.baseline_false_pairs.toLocaleString()} versus ${replication.candidate_false_pairs.toLocaleString()} false relationships; ${pct(replication.candidate_true_retention)} true-pair retention. Holm-adjusted p across the three secondary conditions: ${replication.secondary_holm_p.toFixed(4)}. This compares the previous method, not the new conservative rule.`;
   const v=study.by_noise[mode];
   $('veto-context').textContent=`Pooled remaining false pairs: ${v.baseline_false_pairs.toLocaleString()} versus ${v.candidate_false_pairs.toLocaleString()}. Paired 95% interval for fewer false pairs: ${v.paired_sum_ci95.map(x=>x.toLocaleString(undefined,{maximumFractionDigits:1})).join(' to ')}. ${v.holm_p!==undefined?'Holm-adjusted p: '+v.holm_p.toFixed(4):'Independent-error control; unadjusted p: '+v.one_sided_p.toFixed(4)}. Candidate pooled true-pair retention: ${pct(v.candidate_true_retention)}.`;
  }
  $('veto-promotion').textContent=study.promoted?'The predeclared promotion criteria passed in this simulation study. This does not establish real-reviewer reliability.':'The predeclared promotion criteria did not pass. The workflow uses conservative guidance, while algorithmic superiority remains unproven.';
  $('veto-mode').onchange=renderVeto;renderVeto();
 }
}catch(error){console.error(error);}
