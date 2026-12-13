"""Mesures de classement, seuils, calibration et complexité."""
import numpy as np
from sklearn.metrics import (accuracy_score, auc, average_precision_score, brier_score_loss,
                             confusion_matrix, fbeta_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score)


def select_threshold(y, scores):
    # Prefer the higher threshold for F2 ties (fewer alerts).
    precision, recall, thresholds = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    f2 = np.divide(5 * p * r, 4 * p + r, out=np.zeros_like(p), where=4 * p + r != 0)
    best = np.flatnonzero(np.isclose(f2, f2.max(), atol=1e-12, rtol=0))[-1]
    return float(thresholds[best])


def ece(y, scores):
    bins = np.minimum((scores * 10).astype(int), 9)
    return sum(float(mask.mean() * abs(y[mask].mean() - scores[mask].mean()))
               for bin_index in range(10) if (mask := bins == bin_index).any())


def metrics(y, scores, threshold=.5):
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    p, r, _ = precision_recall_curve(y, scores)
    return dict(accuracy=accuracy_score(y, pred), precision=precision, recall=recall, f1=f1,
                f2=fbeta_score(y, pred, beta=2, zero_division=0), roc_auc=roc_auc_score(y, scores),
                pr_auc=auc(r, p), average_precision=average_precision_score(y, scores),
                brier=brier_score_loss(y, scores), ece=ece(y, scores), fpr=fp / (fp + tn),
                fnr=fn / (fn + tp), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def feature_contributions(pipe, text):
    tfidf, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    row = tfidf.transform([text]).tocoo()
    coef = clf.coef_[0] if hasattr(clf, "coef_") else clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    names = tfidf.get_feature_names_out()
    return sorted([(str(names[i]), float(value * coef[i])) for i, value in zip(row.col, row.data)],
                  key=lambda item: -abs(item[1]))


def parameters(estimator):
    if hasattr(estimator, "calibrated_classifiers_"):
        return sum(parameters(f.estimator) + 2 * len(f.calibrators)
                   for f in estimator.calibrated_classifiers_)
    if not hasattr(estimator, "named_steps"):
        return 0
    clf = estimator.named_steps["clf"]
    if hasattr(clf, "coef_"):
        return clf.coef_.size + clf.intercept_.size
    return clf.feature_log_prob_.size + clf.class_log_prior_.size
