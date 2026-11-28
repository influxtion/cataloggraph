"""Controlled attribute-evidence arm; identical backbone and training budget."""
from pathlib import Path
from cataloggraph import controlled
controlled.ROOT=Path('experiments/identifier-v1')
controlled.CONFIG={**controlled.CONFIG,'arms':['identifier'],
    'serialization_extension':'Prepend shared and per-listing alphanumeric model tokens extracted only from title. No external data or gold metadata.',
    'purpose':'Compare explicit identifier evidence against identical-budget plain serialization and Ditto-style MixDA.'}
controlled.train()
