"""Shared 2-step (category -> disease) combination logic, used by v1 and v2 alike.

Notation (n notes, C categories, D diseases):
  p_cat   (n, C)  P(category | note)                       from the step-1 model
  p_cond  (n, D)  P(disease | note, category(disease))     from the step-2 model(s):
                  for each category, the columns of its diseases sum to 1
  dis2cat (D,)    category index of each disease

Soft routing:  score(d) = P(cat(d)) * P(d | cat(d))   -> a proper distribution over all D diseases
Hard routing:  only diseases inside argmax-category keep their score (classic "pipeline" hierarchy)
"""
import numpy as np


def soft_scores(p_cat: np.ndarray, p_cond: np.ndarray, dis2cat: np.ndarray) -> np.ndarray:
    return p_cat[:, dis2cat] * p_cond


def hard_scores(p_cat: np.ndarray, p_cond: np.ndarray, dis2cat: np.ndarray) -> np.ndarray:
    chosen = p_cat.argmax(1)
    mask = dis2cat[None, :] == chosen[:, None]
    # keep a tiny soft score outside the chosen category so Top-5 is still a full ranking
    return np.where(mask, 1.0 + p_cond, soft_scores(p_cat, p_cond, dis2cat) * 1e-3)


def conditional_softmax(logits: np.ndarray, dis2cat: np.ndarray, n_cats: int) -> np.ndarray:
    """Softmax of disease logits within each category group -> p_cond."""
    out = np.zeros_like(logits, dtype=np.float64)
    for c in range(n_cats):
        cols = np.where(dis2cat == c)[0]
        z = logits[:, cols] - logits[:, cols].max(1, keepdims=True)
        e = np.exp(z)
        out[:, cols] = e / e.sum(1, keepdims=True)
    return out


def category_probs_from_diseases(p_dis: np.ndarray, dis2cat: np.ndarray, n_cats: int) -> np.ndarray:
    """For a flat model: P(category) = sum of its diseases' probabilities."""
    out = np.zeros((p_dis.shape[0], n_cats))
    for c in range(n_cats):
        out[:, c] = p_dis[:, dis2cat == c].sum(1)
    return out


def topk(scores: np.ndarray, k: int = 5) -> np.ndarray:
    idx = np.argpartition(-scores, kth=min(k, scores.shape[1] - 1), axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, idx, 1), axis=1)
    return np.take_along_axis(idx, order, 1)
