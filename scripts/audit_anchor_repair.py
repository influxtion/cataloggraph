"""Independently reconstruct correlated-noise votes and final graph metrics."""
import argparse,hashlib,json,struct
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
read=lambda p:json.loads((ROOT/p).read_text(encoding='utf8'))
parser=argparse.ArgumentParser();parser.add_argument('--raw',action='store_true');parser.add_argument('--phase',default='development',choices=['development','evaluation']);parser.add_argument('--stress',action='store_true');parser.add_argument('--category',choices=['camera','notebook','monitor']);args=parser.parse_args()
family='repair-anchor-v2'
assert not args.stress
protocol=read('reports/repair-anchor-protocol.json');checks=0

def uniform(*parts):
    # Match JS JSON.stringify; inputs here contain only ASCII JSON escapes/strings.
    payload=json.dumps(parts,ensure_ascii=False,separators=(',',':')).encode('utf8')
    return struct.unpack('<I',hashlib.sha256(payload).digest()[:4])[0]/4294967296

def metrics(labels,decisions):
    parent={k:k for k in labels};size={k:1 for k in labels}
    def find(a):
        while parent[a]!=a:parent[a]=parent[parent[a]];a=parent[a]
        return a
    for d in decisions:
        if d['action']!='match':continue
        a,b=find(d['a']),find(d['b'])
        if a!=b:
            if size[a]<size[b]:a,b=b,a
            parent[b]=a;size[a]+=size[b]
    for d in decisions:
        if d['action']=='different':assert find(d['a'])!=find(d['b'])
    counts={}
    for ident,label in labels.items():counts.setdefault(find(ident),Counter())[label]+=1
    tp=sum(sum(n*(n-1)//2 for n in c.values()) for c in counts.values())
    allpairs=sum(sum(c.values())*(sum(c.values())-1)//2 for c in counts.values())
    return tp,allpairs-tp,sum(len(c)>1 for c in counts.values())

for category in ([args.category] if args.category else protocol[args.phase]['categories']):
    report=read(f'reports/{family}-{category}.json' if args.stress else f'reports/{family}-{args.phase}-{category}.json')
    assert report['protocol']==protocol;assert len(report['trials'])==len(protocol[args.phase]['seeds'])*len(protocol['noise']);checks+=2
    if args.raw:
        labels=read(f'experiments/repair-correlated-v4/{category}-labels.json')
        source_labels=read(f'experiments/repair-correlated-v4/{category}-sources.json')
    for t in report['trials']:
        assert t['initial_neural_calls']<=512;checks+=1
        if args.raw:
            name=f"{category}-{t['mode']}-{t['seed']}";folder=f'experiments/{family}/{args.phase}'
            initial=read(f'{folder}/{name}.json')
            assert metrics(labels,initial['decisions'])==(t['initial']['true_pairs'],t['initial']['false_pairs'],t['initial']['contaminated_groups']);checks+=1
            assert len(initial['scores'])==initial['calls']<=512;assert len(initial['decisions'])<=512
            wrong=0
            for d in initial['decisions']:
                truth=labels[d['a']]==labels[d['b']]
                source_key=json.dumps(sorted([source_labels[d['a']],source_labels[d['b']]]),separators=(',',':'))
                mode=t['mode'];shared_key=json.dumps(sorted([labels[d['a']],labels[d['b']]]),separators=(',',':')) if mode=='entity-shared' else d['content'] if mode=='pair-shared' else source_key
                shared=mode!='independent' and uniform('shared-v1',category,t['seed'],mode,shared_key)<.02
                residual=.03 if mode=='independent' else (.03-.02)/.98
                flip=shared or uniform('residual-v1',category,t['seed'],mode,d['content'],'initial')<residual
                assert (d['action']=='match')==(truth!=flip);wrong+=int(flip);checks+=1
            assert wrong==initial['wrong'];checks+=3
        for method,result in t['methods'].items():
            assert result['judgments']<=96;assert result['true_pairs']<=t['initial']['true_pairs'];assert result['false_pairs']<=t['initial']['false_pairs'];checks+=3
            if not args.raw:continue
            strategy='sequential' if method in ['support','impact'] else 'confirmed' if method=='direct' else 'diverse';saved=read(f'{folder}/{name}-{method}-trace.json');trace=saved['trace'];assert saved['summary']==result
            decisions=[dict(d) for d in initial['decisions']];lookup={d['key']:d for d in decisions};used=0;seen=set();contents=set();sources=set()
            for item in trace:
                assert item['key'] not in seen;seen.add(item['key']);assert lookup[item['key']]['action']=='match'
                if strategy=='diverse' and 'anchorVotes' not in item:
                    adj={k:[] for k in labels}
                    for d in decisions:
                        if d['action']=='match':adj[d['a']].append((d['b'],d['key']));adj[d['b']].append((d['a'],d['key']))
                    def path(a,b):
                        stack=[(a,[])];visited={a}
                        while stack:
                            u,edges=stack.pop()
                            if u==b:return set(edges)
                            for v,key in adj[u]:
                                if v not in visited:visited.add(v);stack.append((v,edges+[key]))
                        raise AssertionError('Question does not have a confirmed path')
                    side_paths=[]
                    for q in item['questions'][:3]:
                        edges=path(q['a'],q['b']);assert item['key'] in edges;edges.remove(item['key'])
                        assert all(not edges.intersection(old) for old in side_paths);side_paths.append(edges);checks+=2
                answers=[]
                for i,q in enumerate(item['questions']):
                    truth=labels[q['a']]==labels[q['b']];assert truth==q['truth']
                    assert q['sourceKey']==json.dumps(sorted([source_labels[q['a']],source_labels[q['b']]]),separators=(',',':'))
                    mode=t['mode'];shared_key=json.dumps(sorted([labels[q['a']],labels[q['b']]]),separators=(',',':')) if mode=='entity-shared' else q['content'] if mode=='pair-shared' else q['sourceKey']
                    shared=mode!='independent' and uniform('shared-v1',category,t['seed'],mode,shared_key)<.02
                    residual=.03 if mode=='independent' else (.03-.02)/.98
                    flip=shared or uniform('residual-v1',category,t['seed'],mode,q['content'],f'secondary-{i}')<residual
                    assert q['answer']==(truth!=flip);answers.append(q['answer']);contents.add(q['content']);sources.add(q['sourceKey']);used+=1;checks+=1
                if 'anchorVotes' in item:
                    assert len(answers)%2==0 and len(answers)//2==len(item['anchorVotes'])<=5
                    assert item['required']==int(next(x for x in method if x.isdigit()))
                    contrasts=0;anchors=set()
                    for i,av in enumerate(item['anchorVotes']):
                        assert av['id'] not in anchors;anchors.add(av['id'])
                        q1,q2=item['questions'][2*i:2*i+2];assert q1['b']==q2['b']==av['id']
                        assert {q1['a'],q2['a']}=={lookup[item['key']]['a'],lookup[item['key']]['b']}
                        a,b=answers[2*i:2*i+2];outcome='contrast' if a!=b else 'same' if a else 'uninformative'
                        assert outcome==av['outcome'];contrasts+=int(outcome=='contrast')
                        if outcome=='same' or contrasts>=item['required']:assert i==len(item['anchorVotes'])-1
                    expected=contrasts>=item['required'];assert expected==item['split'];assert used==item['used']
                    if expected:lookup[item['key']]['action']='different'
                    checks+=5*len(anchors);continue
                neg=answers.count(False)
                expected=len(answers)>=3 and neg>=(3 if strategy in ['unanimous','confirmed','diverse'] else 2)
                assert expected==item['split'];assert item['used']==used
                if strategy=='triple':assert len(answers)==3
                elif strategy=='unanimous':assert len(answers)==3 or answers[-1]
                else:
                    if answers[0]:assert len(answers)==1
                    elif strategy=='sequential':assert len(answers)==3
                    else:assert len(answers)==(4 if answers[:3].count(False)==2 else 3)
                if expected:lookup[item['key']]['action']='different'
                checks+=3
            assert used==result['judgments'];assert len(seen)==result['audited_bridges'];assert len(contents)==result['distinct_contents'];assert len(sources)==result['distinct_sources']
            assert metrics(labels,decisions)==(result['true_pairs'],result['false_pairs'],result['contaminated_groups']);checks+=5
print(json.dumps({'checks':checks,'raw':args.raw,'phase':args.phase,'identity_stress':args.stress}))
