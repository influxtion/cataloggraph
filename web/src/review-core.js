// Pure catalog operations, shared by the UI and executable Node tests.
export function parseCSV(text) {
  const rows = []; let row = [], field = '', quoted = false;
  text = text.replace(/^\uFEFF/, '');
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '"') {
      if (quoted && text[i+1] === '"') { field += '"'; i++; }
      else if (quoted || !field) quoted = !quoted;
      else throw new Error('Unexpected quote in CSV field.');
    } else if (!quoted && (c === ',' || c === '\n' || c === '\r')) {
      row.push(field); field = '';
      if (c !== ',') {
        if (row.some(x => x.trim())) rows.push(row);
        row = [];
        if (c === '\r' && text[i+1] === '\n') i++;
      }
    } else field += c;
  }
  if (quoted) throw new Error('CSV has an unclosed quoted field.');
  row.push(field); if (row.some(x => x.trim())) rows.push(row);
  if (rows.length < 2) throw new Error('CSV needs a header and at least one product.');
  const headers = rows.shift().map(x => x.trim().toLowerCase());
  if (new Set(headers).size !== headers.length) throw new Error('CSV contains duplicate column names.');
  return rows.map((r, i) => {
    if (r.length !== headers.length) throw new Error(`CSV row ${i+2} has ${r.length} fields; expected ${headers.length}.`);
    return Object.fromEntries(headers.map((h,j) => [h,r[j].trim()]));
  });
}

export function importCSV(text) {
  const raw = parseCSV(text), records = [], ids = new Set(), products = new Map();
  let skipped = 0;
  for (const r of raw) {
    const handle = r.handle || '';
    const product = r.title ? r : products.get(handle);
    if (r.title && handle) products.set(handle, r);
    // Shopify image-only continuation rows are not new variants.
    if (!r.title && !r['variant sku'] && ![1,2,3].some(i=>r[`option${i} value`])) {
      if(handle&&r['image src']&&product) { skipped++; continue; }
      throw new Error('A row has no title or variant identity. Only Shopify image-only rows can be skipped.');
    }
    if (!product?.title) throw new Error('Each product needs a Title. Shopify continuation rows must follow their product.');
    const options = [1,2,3].map(i => r[`option${i} value`]).filter(x => x && x !== 'Default Title');
    const variant = options.join(' / ');
    const id = r.id || (handle ? handle + (variant ? '::'+variant : '') : 'row-'+(records.length+1));
    if (ids.has(id)) throw new Error(`Duplicate product identifier: ${id}. Add unique IDs or variant options.`);
    ids.add(id);
    records.push({ id, title: product.title + (variant ? ' — '+variant : ''),
      brand: r.brand || product.vendor || product.brand || '',
      description: (r.description || product['body (html)'] || product.description || '').replace(/<[^>]*>/g,' ').replace(/\s+/g,' ').slice(0,1600),
      source: r.source || 'Imported catalog', sku: r.sku || r['variant sku'] || '', handle, variant });
  }
  if (!records.length) throw new Error('No product rows found.');
  if (records.length > 5000) throw new Error('This browser workspace accepts up to 5,000 listings per catalog.');
  return { records, skipped };
}

export function canonical(record) {
  return JSON.stringify(['title','brand','description'].map(k => String(record[k] || '')));
}
export function edgeKey(a,b) { return JSON.stringify([a,b].sort()); }
export function contentKey(a,b) { return JSON.stringify([canonical(a),canonical(b)].sort()); }
export function words(s) { return s.normalize('NFKC').toLowerCase().match(/[\p{L}\p{N}]+/gu) || []; }
export function codes(r) { return [...new Set(words(r.title).filter(t => /[a-z]/.test(t) && /\d/.test(t)))]; }

export function candidates(records, k=12) {
  const counts = records.map(r => {
    const result = new Map(); for (const w of words(r.title+' '+r.brand)) result.set(w,(result.get(w)||0)+1);
    return result;
  });
  const lengths = counts.map(m => [...m.values()].reduce((a,b)=>a+b,0));
  const avg = lengths.reduce((a,b)=>a+b,0)/Math.max(1,records.length);
  const postings = new Map();
  counts.forEach((m,i) => m.forEach((tf,t) => { if (!postings.has(t)) postings.set(t,[]); postings.get(t).push([i,tf]); }));
  const edges = new Map();
  counts.forEach((m,i) => {
    const scores = new Map();
    m.forEach((_,t) => {
      const p = postings.get(t);
      // Bound common-term work; rare model/brand terms still retrieve candidates.
      if (p.length > Math.max(100,records.length*.35)) return;
      const idf = Math.log1p((records.length-p.length+.5)/(p.length+.5));
      for (const [j,tf] of p) if (i !== j) scores.set(j,(scores.get(j)||0)+idf*tf*2.2/(tf+1.2*(.25+.75*lengths[j]/Math.max(1,avg))));
    });
    [...scores].sort((a,b)=>b[1]-a[1] || records[a[0]].id.localeCompare(records[b[0]].id)).slice(0,k).forEach(([j,score])=>{
      const key = edgeKey(records[i].id,records[j].id);
      if (!edges.has(key) || edges.get(key).retrieval < score) edges.set(key,{key,a:records[i].id,b:records[j].id,retrieval:score});
    });
  });
  return [...edges.values()].sort((a,b)=>b.retrieval-a.retrieval || a.key.localeCompare(b.key));
}

export function validDecisions(records, decisions) {
  const byId = new Map(records.map(r=>[r.id,r]));
  return decisions.filter(d=>byId.has(d.a) && byId.has(d.b) && d.content === contentKey(byId.get(d.a),byId.get(d.b)));
}

export function groups(records, decisions) {
  const parent=new Map(records.map(r=>[r.id,r.id])),size=new Map(records.map(r=>[r.id,1]));
  const find=a=>{let root=a;while(parent.get(root)!==root)root=parent.get(root);while(a!==root){const next=parent.get(a);parent.set(a,root);a=next;}return root;};
  const current=validDecisions(records,decisions);
  // All positive evidence is monotone. A negative constraint is violated iff
  // its endpoints share a final component, so validate once after all unions.
  for(const d of current)if(d.action==='match'){
    let a=find(d.a),b=find(d.b);if(a===b)continue;
    if(size.get(a)<size.get(b))[a,b]=[b,a];parent.set(b,a);size.set(a,size.get(a)+size.get(b));
  }
  for(const d of current)if(d.action==='different'&&find(d.a)===find(d.b))throw new Error('This merge would join products marked different. Undo the conflicting review first.');
  const result=new Map();
  for(const r of records){const id=find(r.id);if(!result.has(id))result.set(id,[]);result.get(id).push(r.id);}
  return [...result.values()].map(x=>x.sort()).sort((a,b)=>a[0].localeCompare(b[0]));
}

export function decide(state, a, b, action) {
  if(a===b || !['match','different'].includes(action)) throw new Error('Invalid review decision.');
  const byId=new Map(state.records.map(r=>[r.id,r]));
  if(!byId.has(a)||!byId.has(b)) throw new Error('Product no longer exists.');
  const key=edgeKey(a,b);
  const decision={a,b,key,action,content:contentKey(byId.get(a),byId.get(b)),at:new Date().toISOString()};
  const decisions=validDecisions(state.records,state.decisions).filter(d=>d.key!==key).concat(decision);
  groups(state.records,decisions);
  return {...state,decisions,revision:state.revision+1};
}

export function unresolvedEdges(records,decisions,edges,partition=null) {
  const valid=validDecisions(records,decisions),reviewed=new Set(valid.map(d=>d.key));
  const component=new Map();(partition||groups(records,valid)).forEach((g,i)=>g.forEach(id=>component.set(id,i)));
  const componentKey=(a,b)=>edgeKey(String(component.get(a)),String(component.get(b)));
  const blocked=new Set(valid.filter(d=>d.action==='different').map(d=>componentKey(d.a,d.b)));
  return edges.filter(e=>!reviewed.has(e.key)&&component.get(e.a)!==component.get(e.b)&&!blocked.has(componentKey(e.a,e.b)));
}

export function edit(state,id,patch) {
  const records=state.records.map(r=>r.id===id?{...r,...patch,id}:r);
  if(records.some(r=>!r.title.trim())) throw new Error('A product title cannot be empty.');
  return {...state,records,decisions:validDecisions(records,state.decisions),revision:state.revision+1};
}

export function exportCSV(state) {
  const clusters=new Map(); groups(state.records,state.decisions).forEach((g,i)=>g.forEach(id=>clusters.set(id,'group-'+(i+1))));
  const safe=v=>{ const s=String(v??''); return '"'+(/^(?:\s*[=+@\-]|[\t\r\n])/.test(s)?"'"+s:s).replaceAll('"','""')+'"'; };
  return [['id','title','brand','sku','handle','variant','reviewed_group'],...state.records.map(r=>[r.id,r.title,r.brand,r.sku,r.handle,r.variant,clusters.get(r.id)])].map(r=>r.map(safe).join(',')).join('\r\n');
}
