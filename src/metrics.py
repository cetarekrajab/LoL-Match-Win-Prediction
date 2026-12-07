import numpy as np


# confusion matrix counts
def confusion(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return tn, fp, fn, tp


def accuracy(y, pred):
    return float((np.asarray(y) == np.asarray(pred)).mean())


def precision(y, pred):
    tn, fp, fn, tp = confusion(y, pred)
    return tp / (tp + fp) if tp + fp else 0.0


def recall(y, pred):
    tn, fp, fn, tp = confusion(y, pred)
    return tp / (tp + fn) if tp + fn else 0.0


def f1(y, pred):
    p, r = precision(y, pred), recall(y, pred)
    return 2 * p * r / (p + r) if p + r else 0.0


def log_loss(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


# ROC curve by sweeping the decision threshold over the sorted scores
def roc_curve(y, scores):
    y, scores = np.asarray(y), np.asarray(scores)
    order = np.argsort(-scores, kind="mergesort")
    s, ys = scores[order], y[order]
    tps, fps = np.cumsum(ys), np.cumsum(1 - ys)
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    return np.r_[0, fps[last] / fps[-1]], np.r_[0, tps[last] / tps[-1]]


# area under the ROC curve by the trapezoid rule
def auc(fpr, tpr):
    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) / 2))


def evaluate(y, proba, thr=0.5):
    pred = (proba >= thr).astype(float)
    return {
        "accuracy": accuracy(y, pred), "precision": precision(y, pred),
        "recall": recall(y, pred), "f1": f1(y, pred),
        "auc": auc(*roc_curve(y, proba)), "log_loss": log_loss(y, proba),
    }
