"""Pair classification and blocking metrics with explicit denominators."""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve


def operating_threshold(labels, scores):
    p, r, t = precision_recall_curve(labels, scores)
    f = 2 * p[:-1] * r[:-1] / np.maximum(1e-12, p[:-1] + r[:-1])
    return float(t[np.argmax(f)])


def classification(labels, scores, threshold):
    y = np.asarray(labels, dtype=bool)
    pred = np.asarray(scores) >= threshold
    tp, fp, fn = int(sum(y & pred)), int(sum(~y & pred)), int(sum(y & ~pred))
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(
        n=len(y),
        positives=int(sum(y)),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=int(sum(~y & ~pred)),
        precision=p,
        recall=r,
        f1=2 * p * r / max(1e-12, p + r),
        average_precision=float(average_precision_score(y, scores)),
        threshold=float(threshold),
    )


def retrieval_metrics(rankings, positives, ks=(5, 20, 50, 100)):
    total = sum(map(len, positives.values()))
    result = {}
    for k in ks:
        hits = [
            len(set(rankings.get(q, [])[:k]) & truth) for q, truth in positives.items()
        ]
        result[str(k)] = dict(
            hits=sum(hits),
            positives=total,
            recall=sum(hits) / max(total, 1),
            macro_recall=float(
                np.mean([h / len(t) for h, t in zip(hits, positives.values())])
            ),
            queries=len(positives),
            hit_rate=sum(h > 0 for h in hits) / max(1, len(hits)),
        )
    return result


def pr_points(labels, scores, max_points=41):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    indices = np.unique(
        np.linspace(0, len(thresholds) - 1, min(max_points, len(thresholds)), dtype=int)
    )
    return [
        dict(
            threshold=float(thresholds[i]),
            precision=float(precision[i]),
            recall=float(recall[i]),
        )
        for i in indices
    ]
