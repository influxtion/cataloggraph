"""Audit previously unused ALASKA categories at a fixed upstream revision."""
import csv,io,json,tarfile,gzip
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen
from cataloggraph.data import field,sha256,write_json
REV='fb452aef32cd648eae4bcbdc984789b7f6f07960'
HASHES={'camera':'2c22d05c7e161d788c4366eff68f9cf40fa59d50317beb7fbb6f2081818c1e44',
        'notebook':'659d2350b8106faa032bc942689afab616b9d34fabd73c332b9b6d9364be7a59'}
for category in ['camera','notebook']:
    url=f'https://raw.githubusercontent.com/merialdo/research.alaska/{REV}/{category}.tar.gz'
    archive=Path(f'data/raw/alaska-{category}.tar.gz')
    if not archive.exists():
        with urlopen(url,timeout=120) as response:archive.write_bytes(response.read())
    if sha256(archive)!=HASHES[category]:raise ValueError('Archive checksum mismatch: '+category)
    # Read the compressed stream once; random member access on gzip repeatedly
    # decompresses the archive and makes preparation needlessly quadratic.
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(archive.read_bytes())),mode='r:') as tar:
        members={ '/'.join(m.name.split('/')[-2:]):m for m in tar if m.name.endswith('.json') }
        labels=[m for m in tar if m.name.endswith('entity_resolution_gt.csv')]
        assert len(labels)==1,[m.name for m in labels]
        owners=defaultdict(set);assignments=0
        for row in csv.DictReader(io.TextIOWrapper(tar.extractfile(labels[0]),encoding='utf-8-sig')):
            owners[row['spec_id']].add(row['entity_id']);assignments+=1
        records=[];ambiguous=[];missing=[]
        for ident,entities in sorted(owners.items()):
            if len(entities)!=1:ambiguous.append(ident);continue
            member=members.get(ident.replace('//','/')+'.json')
            if member is None:missing.append(ident);continue
            r=json.load(tar.extractfile(member))
            records.append({'id':ident,'title':field(r.get('<page title>')),
                'brand':next((field(v) for k,v in r.items() if k.casefold() in {'brand','manufacturer'}),''),
                'description':' '.join(f'{k} {field(v)}' for k,v in r.items() if k!='<page title>')[:1600],
                'source':ident.split('//')[0],'entity_id':next(iter(entities))})
    write_json(f'experiments/transfer-catalogs/{category}.json',records)
    report={'url':url,'sha256':sha256(archive),'assignments':assignments,'duplicate_assignments':assignments-sum(map(len,owners.values())),
        'ambiguous_excluded':ambiguous,'missing_excluded':missing,'records':len(records),'entities':len(set(r['entity_id'] for r in records))}
    write_json(f'reports/transfer-{category}-data.json',report);print(json.dumps(report),flush=True)
