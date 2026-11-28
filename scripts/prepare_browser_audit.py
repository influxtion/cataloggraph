"""Materialize public benchmark inputs for a local browser audit (not shipped)."""
from cataloggraph.controlled import development
from cataloggraph.unseen import read
from cataloggraph.data import write_json
_, _, valid, _ = development()
test, _ = read('test')
def text_only(pairs):
    return [[{k: r.get(k, '') for k in ('title','brand','description')} for r in p] for p in pairs]
write_json('web/dist/audit-local-data.json', {'validation': text_only(valid), 'test': text_only(test)})
print(len(valid), len(test))
