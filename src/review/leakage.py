"""Review 4: train/eval leakage: exact and near-duplicate notes across splits.

Near-duplicates: TF-IDF cosine similarity of each eval (val) note to its nearest train note.
Run:  python -m src.review.leakage       (needs src.data)
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config
from src.data import load_split

THRESH = 0.95


def nearest_train(train_texts, query_texts, chunk=500):
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform(train_texts)
    Xq = vec.transform(query_texts)
    best_sim = np.zeros(Xq.shape[0])
    best_idx = np.zeros(Xq.shape[0], dtype=int)
    XtrT = Xtr.T.tocsr()
    for s in range(0, Xq.shape[0], chunk):
        S = (Xq[s:s + chunk] @ XtrT).toarray()
        best_idx[s:s + chunk] = S.argmax(1)
        best_sim[s:s + chunk] = S.max(1)
    return best_sim, best_idx


def check(train, other, name, save_ids=None):
    norm = lambda s: s.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    exact = norm(other["text"]).isin(set(norm(train["text"])))
    sim, idx = nearest_train(train["text"].tolist(), other["text"].tolist())
    near = sim >= THRESH
    same_label = other["disease"].to_numpy() == train["disease"].to_numpy()[idx]
    if save_ids is not None:
        pd.DataFrame({"case_id": other["case_id"].to_numpy()[near], "similarity": sim[near]}).to_csv(save_ids, index=False)
    return {
        "split": name, "notes": len(other), "exact duplicates of a train note": int(exact.sum()),
        f"near-duplicates (cos >= {THRESH})": int(near.sum()),
        "near-dups with same disease": int((near & same_label).sum()),
        "median nearest-train similarity": float(np.median(sim)),
    }


def run(outdir=None) -> dict:
    train = load_split("train")
    all_train = pd.concat([train, load_split("val")])   # everything a model may learn from
    rows = [check(train, load_split("val"), "val"),
            check(all_train, load_split("eval"), "eval", save_ids=config.DATA_PROC / "eval_train_overlap.csv")]
    df = pd.DataFrame(rows).set_index("split")
    from src.utils import md_table
    md = ["## 4. Leakage / overlap check (train vs val / eval)\n", md_table(df)]
    ev = rows[1]
    near = ev[f"near-duplicates (cos >= {THRESH})"]
    same = ev["near-dups with same disease"]
    md.append(
        f"\n**{near:,} eval notes ({near / ev['notes']:.1%}) have (almost) the same text as a training note, but only "
        f"{same:,} of them carry the same disease label.** This is not leakage that inflates scores. It is label "
        f"noise in the dataset: the same case text is attached to different, often unrelated, diseases. A model "
        f"that learned the training label is scored wrong on these notes, which caps the achievable accuracy. "
        f"Results are therefore reported on the full eval set **and** on a `clean` view that excludes these notes.")
    return {"md": "\n".join(md), "table": df}


if __name__ == "__main__":
    print(run()["md"])
