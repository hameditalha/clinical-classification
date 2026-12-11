"""Load, clean and split the raw Kaggle CSVs into processed parquet files.

Run:  python -m src.data

Outputs (data/processed/):
  train.parquet / val.parquet  stratified 90/10 split of the training CSV
  eval.parquet                 cleaned evaluation CSV (final test set, never used for tuning)
  diseases.csv                 one row per disease: synonyms, codes, n_train, category, label id
  disease_to_category.csv      disease -> category (the fixed hierarchy)
  eval_subset_1000.csv         fixed stratified subset of eval used for the 3-way (v1/v2/v3) comparison
"""
import json

import numpy as np
import pandas as pd
from ftfy import fix_text
from sklearn.model_selection import train_test_split

from src import config
from src.categories import OTHER, assign_categories

COLS = {"CaseSummary": "text", "Disease": "disease", "Synonyms": "synonyms",
        "ICD-10": "icd10", "ICD-11": "icd11", "OMIM": "omim", "GARD": "gard", "UMLS": "umls"}


def _fix(s):
    return fix_text(s).strip() if isinstance(s, str) else s


def load_raw(path) -> pd.DataFrame:
    """Read a raw CSV and normalise column names. case_id = row number in the raw file."""
    df = pd.read_csv(path, encoding="utf-8", low_memory=False)
    df = df.rename(columns=COLS)[list(COLS.values())]
    df.insert(0, "case_id", np.arange(len(df)))
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["text", "disease", "synonyms"]:
        df[c] = df[c].map(_fix)
    df["text"] = df["text"].fillna("").str.replace(r"\s+", " ", regex=True).str.strip()
    df = df[(df["text"].str.len() > 0) & df["disease"].notna()]
    return df.reset_index(drop=True)


def build_disease_table(train: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    meta_cols = ["synonyms", "icd10", "icd11", "omim", "gard", "umls"]
    both = pd.concat([train, ev])
    meta = both.groupby("disease")[meta_cols].first()
    meta["n_train"] = train["disease"].value_counts().reindex(meta.index).fillna(0).astype(int)
    meta["n_eval"] = ev["disease"].value_counts().reindex(meta.index).fillna(0).astype(int)
    meta = meta.reset_index()
    meta["category"] = assign_categories(meta)
    # label ids: only diseases seen in training form the model's label space
    seen = meta[meta.n_train > 0].sort_values("disease")
    meta["label"] = meta["disease"].map({d: i for i, d in enumerate(seen["disease"])}).fillna(-1).astype(int)
    return meta.sort_values(["label", "disease"]).reset_index(drop=True)


def stratified_split(df: pd.DataFrame):
    counts = df["disease"].value_counts()
    single = df["disease"].map(counts) < 2           # singletons cannot be stratified -> train
    rest = df[~single]
    tr, va = train_test_split(rest, test_size=config.VAL_FRAC, stratify=rest["disease"],
                              random_state=config.SEED)
    return pd.concat([tr, df[single]]).sort_values("case_id"), va.sort_values("case_id")


def make_eval_subset(ev: pd.DataFrame, n: int) -> pd.DataFrame:
    """Fixed subset of eval, stratified by category (proportional allocation)."""
    frac = n / len(ev)
    parts = []
    for _, g in ev.groupby("category"):
        k = max(1, int(round(len(g) * frac)))
        parts.append(g.sample(min(k, len(g)), random_state=config.SEED))
    sub = pd.concat(parts)
    if len(sub) > n:
        sub = sub.sample(n, random_state=config.SEED)
    elif len(sub) < n:
        extra = ev.drop(sub.index).sample(n - len(sub), random_state=config.SEED)
        sub = pd.concat([sub, extra])
    return sub.sort_values("case_id")


def attach_labels(df, diseases):
    m = diseases.set_index("disease")
    df = df.copy()
    df["category"] = df["disease"].map(m["category"]).fillna(OTHER)
    df["label"] = df["disease"].map(m["label"]).fillna(-1).astype(int)
    return df


def main():
    config.DATA_PROC.mkdir(parents=True, exist_ok=True)
    raw_tr, raw_ev = load_raw(config.TRAIN_CSV), load_raw(config.EVAL_CSV)
    tr, ev = clean(raw_tr), clean(raw_ev)
    n_before = len(tr)
    tr = tr.drop_duplicates(subset=["text", "disease"]).reset_index(drop=True)
    print(f"train: {len(raw_tr)} raw -> {n_before} after cleaning -> {len(tr)} after dedup")
    print(f"eval : {len(raw_ev)} raw -> {len(ev)} after cleaning")

    diseases = build_disease_table(tr, ev)
    tr, ev = attach_labels(tr, diseases), attach_labels(ev, diseases)
    train, val = stratified_split(tr)

    train.to_parquet(config.TRAIN_PQ, index=False)
    val.to_parquet(config.VAL_PQ, index=False)
    ev.to_parquet(config.EVAL_PQ, index=False)
    diseases.to_csv(config.DISEASES_CSV, index=False)
    diseases[diseases.n_train > 0][["disease", "category", "label"]].to_csv(
        config.DISEASE_TO_CAT_CSV, index=False)
    sub = make_eval_subset(ev, config.EVAL_SUBSET_N)
    sub[["case_id", "disease", "category"]].to_csv(config.EVAL_SUBSET_CSV, index=False)

    n_seen = int((diseases.n_train > 0).sum())
    unseen_eval = diseases[(diseases.n_train == 0) & (diseases.n_eval > 0)]
    summary = {
        "train_rows": len(train), "val_rows": len(val), "eval_rows": len(ev),
        "train_diseases": n_seen, "categories": int(diseases.loc[diseases.n_train > 0, "category"].nunique()),
        "eval_diseases": int((diseases.n_eval > 0).sum()),
        "eval_diseases_unseen_in_train": len(unseen_eval),
        "eval_rows_unseen_disease": int((ev.label < 0).sum()),
        "eval_subset_rows": len(sub),
    }
    (config.DATA_PROC / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


def load_split(name: str) -> pd.DataFrame:
    return pd.read_parquet({"train": config.TRAIN_PQ, "val": config.VAL_PQ, "eval": config.EVAL_PQ}[name])


def load_diseases(seen_only=True) -> pd.DataFrame:
    d = pd.read_csv(config.DISEASES_CSV)
    return d[d.label >= 0].sort_values("label").reset_index(drop=True) if seen_only else d


def label_space():
    """Returns (disease names in label order, category names, dis2cat int array)."""
    d = load_diseases()
    cats = sorted(d["category"].unique())
    cat_idx = {c: i for i, c in enumerate(cats)}
    return d["disease"].tolist(), cats, d["category"].map(cat_idx).to_numpy()


if __name__ == "__main__":
    main()
