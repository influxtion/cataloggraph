"""Learned pair scorers share a positive-class probability interface."""

import re
import unicodedata
from functools import lru_cache

import joblib
import numpy as np
from rapidfuzz import fuzz
from threadpoolctl import threadpool_limits

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


def normalize(value):
    return " ".join(unicodedata.normalize("NFKC", str(value or "")).casefold().split())


def text(record):
    return " ".join(
        str(record.get(k) or "") for k in ("title", "brand", "description")
    )[:1600]


@lru_cache(maxsize=32768)
def profile(title, brand, desc):
    title, brand, desc = map(normalize, (title, brand, desc))
    tokens = set(re.findall(r"[^\W_]+", title))
    words = set(re.findall(r"[^\W_]+", desc[:512]))
    codes = {
        s for s in tokens if any(c.isalpha() for c in s) and any(c.isdigit() for c in s)
    }
    numbers = set(re.findall(r"\d+(?:\.\d+)?", title))
    return title, brand, tokens, words, codes, numbers


def overlap(left, right):
    common = len(left & right)
    return [
        common / max(1, len(left | right)),
        common / max(1, min(len(left), len(right))),
        float(bool(left and right)),
    ]


def canonical_pair(pair):
    """Deterministic orientation without using listing IDs, sources, or labels."""
    return tuple(
        sorted(
            pair,
            key=lambda r: tuple(
                str(r.get(k) or "") for k in ("title", "brand", "description")
            ),
        )
    )


def features(pair):
    a, b = (
        profile(*(str(r.get(k) or "") for k in ("title", "brand", "description")))
        for r in pair
    )
    out = [
        fuzz.ratio(a[0], b[0]) / 100,
        fuzz.token_sort_ratio(a[0], b[0]) / 100,
        fuzz.token_set_ratio(a[0], b[0]) / 100,
        fuzz.WRatio(a[0], b[0]) / 100,
        float(bool(a[1]) and a[1] == b[1]),
        float(bool(a[1] and b[1])),
        min(len(a[0]), len(b[0])) / max(1, len(a[0]), len(b[0])),
    ]
    for i in (2, 3, 4, 5):
        out.extend(overlap(a[i], b[i]))
    out.append(max(overlap(a[2], b[3])[0], overlap(b[2], a[3])[0]))
    return out


class FastScorer:
    def __init__(self, estimator):
        self.estimator = estimator

    @classmethod
    def load(cls, path):
        return cls(joblib.load(path))

    def predict_proba(self, pairs):
        if not len(pairs):
            return np.empty(0)
        with threadpool_limits(limits=2):
            return self.estimator.predict_proba(
                np.asarray([features(p) for p in pairs], dtype=np.float32)
            )[:, 1]


ROBERTA = "FacebookAI/roberta-base"
ROBERTA_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"


def hf_args(checkpoint):
    revisions = {MODEL: REVISION, ROBERTA: ROBERTA_REVISION}
    return {"revision": revisions[checkpoint]} if checkpoint in revisions else {}


class CrossScorer:
    def __init__(self, model, tokenizer, device, max_length=192):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.max_length = max_length

    @classmethod
    def load(cls, path, device=None):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        model = AutoModelForSequenceClassification.from_pretrained(
            path, **hf_args(path)
        )
        return cls(
            model,
            AutoTokenizer.from_pretrained(path, **hf_args(path)),
            device or ("cuda" if torch.cuda.is_available() else "cpu"),
            getattr(model.config, "cataloggraph_max_length", 192),
        )

    def tokens(self, pairs):
        left, right = zip(*pairs)
        return self.tokenizer(
            list(map(text, left)),
            list(map(text, right)),
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

    def predict_proba(self, pairs, batch_size=64):
        import torch

        self.model.eval()
        scores = []
        with torch.inference_mode():
            for i in range(0, len(pairs), batch_size):
                z = self.model(
                    **self.tokens(
                        [canonical_pair(p) for p in pairs[i : i + batch_size]]
                    )
                ).logits
                scores.extend(z.float().softmax(-1)[:, 1].cpu().tolist())
        return np.asarray(scores, dtype=np.float32)


class DenseEncoder:
    def __init__(self, path=MODEL, device=None):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(path, **hf_args(path))
        self.model = (
            AutoModel.from_pretrained(path, **hf_args(path)).to(self.device).eval()
        )

    def embed(self, records):
        import torch

        tokens = self.tokenizer(
            [text(r) for r in records],
            padding=True,
            truncation=True,
            max_length=96,
            return_tensors="pt",
        ).to(self.device)
        hidden = self.model(**tokens).last_hidden_state
        mask = tokens.attention_mask.unsqueeze(-1)
        mean = (hidden * mask).sum(1) / mask.sum(1)
        return torch.nn.functional.normalize(mean.float())

    def encode(self, records, batch_size=96):
        import torch

        self.model.eval()
        with torch.inference_mode():
            vectors = [
                self.embed(records[i : i + batch_size]).cpu().numpy()
                for i in range(0, len(records), batch_size)
            ]
        return (
            np.concatenate(vectors)
            if vectors
            else np.empty((0, self.model.config.hidden_size), dtype=np.float32)
        )
