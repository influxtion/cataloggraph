"""Small, explicitly portable gate: the same features and trees run in JS."""
import re
import unicodedata
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from .data import write_json
from .controlled import development

def normalized(s):
    return ' '.join(unicodedata.normalize('NFKC',str(s or '')).lower().split())

def tokens(s):
    return set(re.findall(r'[^\W_]+',normalized(s)))

def overlap(a,b):
    return [len(a&b)/max(1,len(a|b)),len(a&b)/max(1,min(len(a),len(b))),float(bool(a and b))]

def features(pair):
    a,b=pair
    ta,tb=[normalized(r.get('title')) for r in pair]
    wa,wb=tokens(ta),tokens(tb)
    da,db=[tokens(str(r.get('description') or '')[:1600]) for r in pair]
    ca,cb=[{x for x in w if any(c.isalpha() for c in x) and any(c.isdigit() for c in x)} for w in (wa,wb)]
    na,nb=[set(re.findall(r'\d+',t)) for t in (ta,tb)]
    ba,bb=[normalized(r.get('brand')) for r in pair]
    return [*overlap(wa,wb),*overlap(da,db),*overlap(ca,cb),*overlap(na,nb),
        float(bool(ba) and ba==bb),float(bool(ba and bb)),
        min(len(ta),len(tb))/max(1,len(ta),len(tb)),
        max(overlap(wa,db)[1],overlap(wb,da)[1]),
        *overlap({ta[i:i+2] for i in range(len(ta)-1)},{tb[i:i+2] for i in range(len(tb)-1)})]

def fit():
    train,y,valid,v=development()
    x=np.array([features(p) for p in train],dtype=np.float32)
    z=np.array([features(p) for p in valid],dtype=np.float32)
    model=HistGradientBoostingClassifier(max_iter=220,max_leaf_nodes=15,learning_rate=.075,l2_regularization=2,early_stopping=False,random_state=17)
    with threadpool_limits(limits=2):
        model.fit(x,y)
        p=model.predict_proba(z)[:,1]
    trees=[]
    for stage in model._predictors:
        nodes=stage[0].nodes
        trees.append([[int(n['feature_idx']),float(n['num_threshold']),int(n['left']),int(n['right']),float(n['value']),int(n['is_leaf'])] for n in nodes])
    result=dict(base=float(model._baseline_prediction[0,0]),trees=trees,features=len(x[0]),version='portable-v1')
    write_json('web/dist/gate.json',result)
    np.save('experiments/portable-valid.npy',p)
    import joblib
    joblib.dump(model,'experiments/portable-gate.joblib')
    write_json('web/test/gate-fixtures.json',[dict(pair=pair,features=features(pair),probability=float(p[i])) for i,pair in enumerate(valid[:30])])
    print('Portable gate fitted and exported.',flush=True)

if __name__=='__main__':fit()
