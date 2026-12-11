"""v1: classic ML, TF-IDF features + linear models, flat and 2-step hierarchical.

  stage 1 : multinomial LogisticRegression        note -> category        (~20 classes)
  stage 2 : one SGD logistic model per category   note -> disease | category
  flat    : one SGD logistic model                 note -> disease         (1,393 classes, control)

Hyper-parameters (C, alpha) are tuned on the validation split. Usage:
  python -m src.v1_classic                # tune + train + save to models/v1/v1.joblib
  python -m src.v1_classic --no_tune      # use defaults (faster)
  python -m src.v1_classic --char         # add character n-gram features (slower, more RAM)
"""
import argparse
import time
from functools import lru_cache

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, SGDClassifier

from src import config
from src.data import label_space, load_split
from src.features import Features
from src.hierarchy import category_probs_from_diseases, hard_scores, soft_scores
from src.utils import write_json

MODEL_PATH = config.MODELS / "v1" / "v1.joblib"



def make_sgd(alpha):
    return SGDClassifier(loss="log_loss", alpha=alpha, max_iter=30, tol=1e-4, class_weight="balanced",
                         n_jobs=-1, random_state=config.SEED)


def _shrink(model):
    """Store coefficients as float32 to halve model size on disk."""
    if model is not None and hasattr(model, "coef_"):
        model.coef_ = model.coef_.astype(np.float32)
    return model


# ---------------------------------------------------------------- stages
def fit_stage1(X, ycat, C):
    return LogisticRegression(C=C, max_iter=300, class_weight="balanced").fit(X, ycat)


def fit_stage2(X, ylab, ycat, n_cats, alpha):
    models = {}
    for c in range(n_cats):
        rows = np.where(ycat == c)[0]
        classes = np.unique(ylab[rows])
        models[c] = (None if len(classes) == 1 else _shrink(make_sgd(alpha).fit(X[rows], ylab[rows])), classes)
    return models


def stage1_proba(m, X, n_cats):
    p = np.zeros((X.shape[0], n_cats))
    p[:, m.classes_] = m.predict_proba(X)
    return p


def stage2_proba(models, X, n_dis):
    p = np.zeros((X.shape[0], n_dis))
    for model, classes in models.values():
        if model is None:
            p[:, classes] = 1.0
        else:
            p[:, model.classes_] = model.predict_proba(X)
    return p


def flat_proba(m, X, n_dis):
    p = np.zeros((X.shape[0], n_dis))
    p[:, m.classes_] = m.predict_proba(X)
    return p


def acc(scores, y):
    return float((scores.argmax(1) == y).mean())


# ---------------------------------------------------------------- training
def train(tune=True, char=False):
    t0 = time.time()
    diseases, cats, dis2cat = label_space()
    tr, va = load_split("train"), load_split("val")
    ytr, yva = tr["label"].to_numpy(), va["label"].to_numpy()
    ctr, cva = dis2cat[ytr], dis2cat[yva]

    feats = Features(char=char)
    Xtr = feats.fit_transform(tr["text"].tolist())
    Xva = feats.transform(va["text"].tolist())
    print(f"[v1] features: {Xtr.shape[1]:,}  train {Xtr.shape[0]:,}  val {Xva.shape[0]:,}  ({time.time()-t0:.0f}s)")

    grid_C = [16.0, 64.0, 256.0] if tune else [64.0]
    grid_a = [1e-6, 3e-6, 1e-5] if tune else [3e-6]
    log = {"stage1": {}, "stage2": {}, "flat": {}}

    # stage 1: category model
    best = (-1, None)
    for C in grid_C:
        m = fit_stage1(Xtr, ctr, C)
        a = acc(stage1_proba(m, Xva, len(cats)), cva)
        log["stage1"][C] = a
        print(f"[v1] stage1 C={C:<5} val category acc={a:.4f}  ({time.time()-t0:.0f}s)")
        best = max(best, (a, C), key=lambda t: t[0])
        if best[1] == C:
            stage1 = m
    p_cat_va = stage1_proba(stage1, Xva, len(cats))

    # stage 2: per-category disease models, tuned on end-to-end (soft) val accuracy
    best = (-1, None)
    for a_ in grid_a:
        m2 = fit_stage2(Xtr, ytr, ctr, len(cats), a_)
        a = acc(soft_scores(p_cat_va, stage2_proba(m2, Xva, len(diseases)), dis2cat), yva)
        log["stage2"][a_] = a
        print(f"[v1] stage2 alpha={a_:<7} val top1 (hier)={a:.4f}  ({time.time()-t0:.0f}s)")
        if a > best[0]:
            best, stage2 = (a, a_), m2
        else:
            del m2

    # flat control
    best = (-1, None)
    for a_ in grid_a:
        m = _shrink(make_sgd(a_).fit(Xtr, ytr))
        a = acc(flat_proba(m, Xva, len(diseases)), yva)
        log["flat"][a_] = a
        print(f"[v1] flat   alpha={a_:<7} val top1 (flat)={a:.4f}  ({time.time()-t0:.0f}s)")
        if a > best[0]:
            best, flat = (a, a_), m
        else:
            del m

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"features": feats, "stage1": stage1, "stage2": stage2, "flat": flat,
                 "diseases": diseases, "cats": cats, "dis2cat": dis2cat}, MODEL_PATH, compress=3)
    write_json({"tuning_val_scores": log, "char_features": char, "minutes": (time.time() - t0) / 60},
               config.REPORTS / "v1_training_log.json")
    print(f"[v1] saved {MODEL_PATH}  total {(time.time()-t0)/60:.1f} min")


# ---------------------------------------------------------------- inference
@lru_cache(maxsize=1)
def load(path=str(MODEL_PATH)):
    return joblib.load(path)


def predict_scores(texts, path=str(MODEL_PATH)):
    """Returns {system: (p_cat (n,C), disease scores (n,D))} for v1-flat / v1-hier / v1-hier-hard."""
    b = load(path)
    nC, nD, dis2cat = len(b["cats"]), len(b["diseases"]), b["dis2cat"]
    X = b["features"].transform(list(texts))
    p_cat = stage1_proba(b["stage1"], X, nC)
    p_cond = stage2_proba(b["stage2"], X, nD)
    p_flat = flat_proba(b["flat"], X, nD)
    return {
        "v1-flat": (category_probs_from_diseases(p_flat, dis2cat, nC), p_flat),
        "v1-hier": (p_cat, soft_scores(p_cat, p_cond, dis2cat)),
        "v1-hier-hard": (p_cat, hard_scores(p_cat, p_cond, dis2cat)),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no_tune", action="store_true")
    ap.add_argument("--char", action="store_true")
    a = ap.parse_args()
    train(tune=not a.no_tune, char=a.char)
