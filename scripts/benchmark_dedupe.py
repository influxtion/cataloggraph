"""Matched-pair comparator through Dedupe's public training/scoring API."""
import argparse,hashlib,json,os,platform,random,time,unicodedata,logging,faulthandler
from importlib.metadata import version
from pathlib import Path
import dedupe
import numpy as np
from threadpoolctl import threadpool_limits
from cataloggraph import unseen
from cataloggraph.metrics import classification,operating_threshold

root=Path(__file__).resolve().parents[1];os.chdir(root)
folder=root/'experiments/dedupe-v1';folder.mkdir(parents=True,exist_ok=True)
def save(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
def normalize(r):
 def field(k):return ' '.join(unicodedata.normalize('NFKC',str(r.get(k) or '')).lower().split())[:1600] or None
 title=field('title') or '';return {'title':title,'title_text':title,'brand':field('brand'),'description':field('description')}
def score(matcher,pairs):
 values=matcher.score((((2*i,normalize(a)),(2*i+1,normalize(b))) for i,(a,b) in enumerate(pairs)))
 result=np.zeros(len(pairs),dtype=np.float64);seen=set()
 for row in values:
  a,b=map(int,row['pairs']);assert a%2==0 and b==a+1;result[a//2]=float(row['score']);seen.add(a//2)
 # Dedupe omits exact-zero scores from its public score output.
 assert len(seen)<=len(pairs);return result
def fit(configuration=None):
 print("Loading pinned training and validation data",flush=True)
 train,y=unseen.read('train');valid,v=unseen.read('valid');entities=unseen.entities(train)
 mask=np.array([all(r['entity_id'] not in entities for r in pair) for pair in valid]);valid=[p for p,k in zip(valid,mask) if k];v=v[mask]
 assert len(train)==19835 and len(valid)==1569
 normalized=[(normalize(a),normalize(b)) for a,b in train];unique={json.dumps(r,sort_keys=True):r for p in normalized for r in p};data=dict(enumerate(unique.values()))
 labels={'match':[p for p,l in zip(normalized,y) if l],'distinct':[p for p,l in zip(normalized,y) if not l]}
 training_file=folder/'training.json';save(training_file,labels)
 info={}
 for name in ([configuration] if configuration else ['string','text','combined']):
  random.seed(17);np.random.seed(17);start=time.perf_counter();print(name,'initializing variables',flush=True)
  variables=[dedupe.variables.String('brand',has_missing=True),dedupe.variables.Text('description',corpus=[r['description'] for r in data.values() if r['description']],has_missing=True)]
  if name in ['string','combined']:variables.append(dedupe.variables.String('title'))
  if name in ['text','combined']:variables.append(dedupe.variables.Text('title_text',corpus=[r['title_text'] for r in data.values()]))
  matcher=dedupe.Dedupe(variables,num_cores=0,in_memory=True)
  print(name,'preparing training',flush=True)
  with training_file.open(encoding='utf8') as stream:matcher.prepare_training(data,training_file=stream,sample_size=1500)
  print(name,'fitting classifier and predicates',flush=True)
  matcher.train(recall=1.0,index_predicates=False)
  print(name,'scoring validation',flush=True)
  path=folder/(name+'.settings');
  with path.open('wb') as stream:matcher.write_settings(stream)
  p=score(matcher,valid);np.save(folder/(name+'-valid.npy'),p);threshold=operating_threshold(v,p)
  info[name]={'validation':classification(v,p,threshold),'fit_and_validation_seconds':time.perf_counter()-start,'settings_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
  print(name,json.dumps(info[name]),flush=True)
 selected=max(info,key=lambda name:info[name]['validation']['average_precision'])
 save(folder/((configuration+'-selection.json') if configuration else 'selection.json'),{'selected':selected,'configurations':info,'training_pairs':len(train),'validation_pairs':len(valid),'protocol':'reports/dedupe-protocol.json','source_commit':os.environ.get('GITHUB_SHA'),'versions':{k:version(k) for k in ['dedupe','BTrees','numpy','scipy','scikit-learn']},'platform':platform.platform()})
def select():
 entries=[json.loads((folder/(name+'-selection.json')).read_text()) for name in ['string','text','combined']]
 info={k:v for e in entries for k,v in e['configurations'].items()}
 assert set(info)=={'string','text','combined'}
 for key in ['training_pairs','validation_pairs','protocol','source_commit','versions']:
  assert all(e[key]==entries[0][key] for e in entries)
 selection={**entries[0],'selected':max(info,key=lambda name:info[name]['validation']['average_precision']),'configurations':info}
 save(folder/'selection.json',selection);print(json.dumps(selection),flush=True)

def test():
 selection=json.loads((folder/'selection.json').read_text());pairs,y=unseen.read('test');assert len(pairs)==4500
 results={}
 for name,config in selection['configurations'].items():
  path=folder/(name+'.settings');assert hashlib.sha256(path.read_bytes()).hexdigest()==config['settings_sha256']
  with path.open('rb') as stream:matcher=dedupe.StaticDedupe(stream,num_cores=0,in_memory=True)
  start=time.perf_counter();p=score(matcher,pairs);elapsed=time.perf_counter()-start;np.save(folder/(name+'-test.npy'),p)
  results[name]={**classification(y,p,config['validation']['threshold']),'test_scoring_seconds':elapsed};print(name,json.dumps(results[name]),flush=True)
 save(root/'reports/dedupe-comparison.json',{'selection':selection,'test':results,'selected':selection['selected'],'selection_sha256':hashlib.sha256((folder/'selection.json').read_bytes()).hexdigest(),'scope':'Pair scoring on fixed known pairs; no claim about Dedupe blocking, clustering, active learning or commercial service.'})
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['fit','select','test']);parser.add_argument('--configuration',choices=['string','text','combined']);args=parser.parse_args()
 logging.basicConfig(level=logging.INFO,format='%(asctime)s %(name)s %(message)s');faulthandler.dump_traceback_later(300,repeat=True)
 with threadpool_limits(limits=2):fit(args.configuration) if args.phase=='fit' else select() if args.phase=='select' else test()
