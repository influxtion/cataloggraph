"""Matched-budget neural comparison; development never reads test labels.

Ditto's CLS linear classifier and MixDA are reimplemented with current PyTorch.
The comparison deliberately shares serialization, initialization, batch order,
optimizer, epochs, and validation selection. This is a controlled adaptation,
not a reproduction of the paper's 50-epoch results.
"""
import argparse
import gc
import hashlib
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .data import write_json
from .metrics import classification, operating_threshold
from .models import ROBERTA, canonical_pair, hf_args
from .unseen import read, entities, MAIN, ADD

ROOT = Path('experiments/controlled-v1')
CONFIG = dict(seeds=[17, 41, 73], arms=['roberta', 'ditto'], epochs=6,
              tokens=192, batch=24, lr=2e-5, weight_decay=.01, warmup=.08,
              alpha_aug=.8, checkpoint='validation average precision',
              threshold='validation maximum F1', backbone=ROBERTA,
              fields=['title', 'brand', 'description'], archives=[MAIN, ADD],
              validation='additional validation pairs with both identities absent from training',
              test_status='Previously reported test; new paired replication, not an untouched discovery set',
              source='https://github.com/megagonlabs/ditto/blob/master/ditto_light/ditto.py',
              adaptations=['attention masks', 'AdamW and BF16 instead of Apex',
                           'canonical pair orientation', 'six epochs for both arms',
                           'exact validation F1 threshold instead of .05 grid'])


def serialize(r):
    return ' '.join('[COL] ' + k + ' [VAL] ' + str(r.get(k) or '')
                    for k in CONFIG['fields'])[:2400]


def deletion(s, rng):
    """Delete one 1–2 word span without deleting attribute marker/name tokens."""
    words = s.split()
    eligible = []
    for i, token in enumerate(words):
        if token in ('[COL]', '[VAL]') or (i and words[i-1] == '[COL]'):
            continue
        eligible.append(i)
    if eligible:
        start = rng.choice(eligible)
        length = rng.choice([1, 2])
        end = start + (2 if length == 2 and start+1 in eligible else 1)
        words[start:end] = []
    return ' '.join(words)


class Matcher(nn.Module):
    def __init__(self, backbone=ROBERTA):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(backbone, **hf_args(backbone))
        self.fc = nn.Linear(self.encoder.config.hidden_size, 2)

    def forward(self, tokens, augmented=None, lam=None):
        hidden = self.encoder(**tokens).last_hidden_state[:, 0]
        if augmented is not None:
            extra = self.encoder(**augmented).last_hidden_state[:, 0]
            hidden = lam * hidden + (1-lam) * extra
        return self.fc(hidden)


def development():
    train, y = read('train')
    valid, v = read('valid')
    seen = entities(train)
    keep = np.array([all(r['entity_id'] not in seen for r in p) for p in valid])
    return train, y, [p for p, k in zip(valid, keep) if k], v[keep]


def strings(pairs, arm='roberta'):
    result=[]
    for pair in pairs:
        pair=canonical_pair(pair)
        if arm=='identifier':
            codes=[]
            for r in pair:
                words=re.findall(r'[^\W_]+',str(r.get('title') or '').lower())
                codes.append(set(w for w in words if any(c.isalpha() for c in w) and any(c.isdigit() for c in w)))
            shared=' '.join(sorted(codes[0]&codes[1]))
            texts=tuple('[COL] shared_model_tokens [VAL] '+shared+' [COL] own_model_tokens [VAL] '+' '.join(sorted(codes[i]))+' '+serialize(r) for i,r in enumerate(pair))
        else:
            texts=tuple(serialize(r) for r in pair)
        result.append(texts)
    return result


def tokenize(tokenizer, pairs, device):
    a, b = zip(*pairs)
    return tokenizer(list(a), list(b), max_length=CONFIG['tokens'],
                     truncation=True, padding=True, return_tensors='pt').to(device)


def predict(model, tokenizer, pairs, device, batch=48):
    model.eval()
    out = []
    with torch.inference_mode():
        for offset in range(0, len(pairs), batch):
            logits = model(tokenize(tokenizer, pairs[offset:offset+batch], device))
            out.extend(logits.float().softmax(-1)[:, 1].cpu().tolist())
    return np.asarray(out, dtype=np.float32)


def train_one(arm, seed):
    folder = ROOT / f'{arm}-{seed}'
    if (folder / 'complete.json').exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train, y, valid, v = development()
    train, valid = strings(train,arm), strings(valid,arm)
    tokenizer = AutoTokenizer.from_pretrained(ROBERTA, **hf_args(ROBERTA))
    model = Matcher().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['lr'], weight_decay=CONFIG['weight_decay'])
    batches = int(np.ceil(len(y) / CONFIG['batch']))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(batches*CONFIG['epochs']*CONFIG['warmup']), batches*CONFIG['epochs'])
    # Independent random streams keep augmentation from changing training order.
    order = np.random.default_rng(seed)
    aug = random.Random(seed+1000)
    beta = np.random.default_rng(seed+2000)
    best = -1
    history = []
    started = time.perf_counter()
    for epoch in range(CONFIG['epochs']):
        model.train()
        start = time.perf_counter()
        losses = 0
        for batch in np.array_split(order.permutation(len(y)), batches):
            pairs = [train[i] for i in batch]
            tokens = tokenize(tokenizer, pairs, device)
            extra = tokenize(tokenizer, [(deletion(a, aug), deletion(b, aug)) for a,b in pairs], device) if arm == 'ditto' else None
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda' and torch.cuda.is_bf16_supported()):
                logits = model(tokens, extra, beta.beta(.8, .8) if extra is not None else None)
                loss = nn.functional.cross_entropy(logits, torch.as_tensor(y[batch], device=device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            scheduler.step()
            losses += loss.item()*len(batch)
        probabilities = predict(model, tokenizer, valid, device)
        metrics = classification(v, probabilities, operating_threshold(v, probabilities))
        record = dict(arm=arm, seed=seed, epoch=epoch+1, seconds=time.perf_counter()-start,
                      loss=losses/len(y), **metrics)
        history.append(record)
        print(json.dumps(record), flush=True)
        if metrics['average_precision'] > best:
            best = metrics['average_precision']
            torch.save(model.state_dict(), folder/'model.pt')
            np.save(folder/'valid.npy', probabilities)
            write_json(folder/'selection.json', record)
        write_json(folder/'history.json', history)
    write_json(folder/'complete.json', dict(seconds=time.perf_counter()-started,
        checkpoint_sha256=hashlib.file_digest((folder/'model.pt').open('rb'), 'sha256').hexdigest()))
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def train():
    ROOT.mkdir(parents=True, exist_ok=True)
    path = ROOT/'protocol.json'
    if path.exists() and json.loads(path.read_text()) != CONFIG:
        raise ValueError('Frozen configuration differs; use a new experiment')
    write_json(path, CONFIG)
    for seed in CONFIG['seeds']:
        for arm in CONFIG['arms']:
            train_one(arm, seed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['train'])
    parser.parse_args()
    train()
