"""Report quadratic weighted kappa on the original integer score scale."""

import numpy as np
from sklearn.metrics import cohen_kappa_score


def qwk(gold, pred, bounds):
    lo, hi = bounds
    if len(gold) == 0 or (np.all(gold == gold[0]) and np.all(pred == gold[0])):
        return None
    return float(
        cohen_kappa_score(
            gold, pred, labels=list(range(lo, hi + 1)), weights="quadratic"
        )
    )


def report(gold, pred, bounds, categories=None):
    result = {"n": len(gold), "qwk": qwk(gold, pred, bounds)}
    if categories is not None:
        result["categories"] = {
            c: report(gold[categories == c], pred[categories == c], bounds)
            for c in sorted(set(categories))
        }
    return result
