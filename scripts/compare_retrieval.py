"""Equal-field BM25 and fusion ablation over the complete 200k catalog."""
import json
import time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from cataloggraph.data import table,pairs,write_json
from cataloggraph.models import text
from cataloggraph.retrieval import BM25,fusion,CACHE
from cataloggraph.benchmark import gold,ranking_scores,publish_freeze

folder=Path('experiments/retrieval-v2');folder.mkdir(parents=True,exist_ok=True)
ids=json.loads((CACHE/'ids.json').read_text())
left,right=table('A'),table('B')
start=time.perf_counter()
if (folder/'lexical.npy').exists():
    lex=np.load(folder/'lexical.npy')
else:
    with threadpool_limits(limits=2):
        index=BM25([text(right[k]) for k in ids['right']])
        print('Indexed full-field reference catalog',flush=True)
        lex=np.concatenate([index.search([text(left[k]) for k in ids['left'][i:i+32]],100) for i in range(0,len(ids['left']),32)])
    np.save(folder/'lexical.npy',lex)
    write_json(folder/'timing.json',{'index_and_query_seconds':time.perf_counter()-start})
rankings={'bm25_title_brand':np.load(CACHE/'lexical.npy'),'bm25_equal_fields':lex}
validation=gold(pairs('valid'))
selected={}
for family in ['dense','trained']:
    dense=np.load(CACHE/(family+'.npy'))
    trials={}
    for w in [.25,.5,.75]:
        result=fusion(lex,dense,w)
        trials[str(w)]=ranking_scores(result,ids,validation)
    best=max(trials,key=lambda w:trials[w]['20']['recall'])
    rankings[family+'_equal_field_fusion']=fusion(lex,dense,float(best))
    selected[family]={'weight':float(best),'validation':trials}
publish_freeze(folder/'selection.json',selected)
test=gold(pairs('test'))
seen={(a,b) for split in ['train','valid'] for a,b,_ in pairs(split)}
clean=gold([r for r in pairs('test') if tuple(r[:2]) not in seen])
report={'fields':'title, brand, description; same 1600-character serializer as dense input, lexical has no subword token cap',
        'selection':selected,'timing':json.loads((folder/'timing.json').read_text()),
        'official':{n:ranking_scores(r,ids,test) for n,r in rankings.items()},
        'pair_disjoint':{n:ranking_scores(r,ids,clean) for n,r in rankings.items()}}
write_json('reports/retrieval-controlled.json',report)
print(json.dumps(report),flush=True)
