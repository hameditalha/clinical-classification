"""Evaluate a model (or an existing predictions CSV) on the evaluation set.

Every system is reduced to the same predictions format, so v1, v2 and v3 are scored identically:
  case_id, true_disease, true_category, pred_category, top1..top5   (disease names)

Usage
  python -m src.evaluate --model v1                         # v1-flat, v1-hier, v1-hier-hard
  python -m src.evaluate --model v2 --model_dir models/v2/hier
  python -m src.evaluate --model v2 --model_dir models/v2/flat
  python -m src.evaluate --preds reports/v3-llm/predictions.csv --name v3-llm
Add --split val to score on the validation split instead (for development).

Outputs reports/<system>/predictions.csv, metrics.json, category_confusion.png
Metric views: full | subset (fixed 1,000-note subset) | seen_only | clean (train-overlap notes removed)
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src import config, plotting
from src.data import label_space, load_diseases, load_split
from src.hierarchy import topk
from src.utils import write_json

TOPK = [f"top{i}" for i in range(1, 6)]


# ---------------------------------------------------------------- predictions
def scores_to_predictions(df, p_cat, scores, diseases, cats) -> pd.DataFrame:
    top = topk(scores, 5)
    names = np.array(diseases, dtype=object)
    out = pd.DataFrame({"case_id": df["case_id"].to_numpy(), "true_disease": df["disease"].to_numpy(),
                        "true_category": df["category"].to_numpy(),
                        "pred_category": np.array(cats, dtype=object)[p_cat.argmax(1)]})
    for i, c in enumerate(TOPK):
        out[c] = names[top[:, i]]
    out["top1_score"] = np.take_along_axis(scores, top[:, :1], 1).ravel()
    return out


# ---------------------------------------------------------------- metrics
def compute_metrics(p: pd.DataFrame, dis_meta: pd.DataFrame) -> dict:
    if len(p) == 0:
        return {"n": 0}
    p = p.fillna({c: "" for c in TOPK + ["pred_category"]})
    cat_of = dis_meta.set_index("disease")["category"].to_dict()
    n_train = dis_meta.set_index("disease")["n_train"].to_dict()
    true = p["true_disease"]
    hit1 = (p["top1"] == true).to_numpy()
    hit5 = np.column_stack([(p[c] == true).to_numpy() for c in TOPK]).any(1)
    top1_cat = p["top1"].map(cat_of).fillna("<none>")
    labels = sorted(true.unique())
    m = {
        "n": int(len(p)),
        "category_acc": float((p["pred_category"] == p["true_category"]).mean()),
        "category_macro_f1": float(f1_score(p["true_category"], p["pred_category"], average="macro",
                                            labels=sorted(p["true_category"].unique()), zero_division=0)),
        "top1_acc": float(hit1.mean()),
        "top5_acc": float(hit5.mean()),
        "macro_f1": float(f1_score(true, p["top1"], labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(true, p["top1"], labels=labels, average="weighted", zero_division=0)),
        "errors": {
            "correct": float(hit1.mean()),
            "wrong_category": float((~hit1 & (top1_cat != p["true_category"]).to_numpy()).mean()),
            "right_category_wrong_disease": float((~hit1 & (top1_cat == p["true_category"]).to_numpy()).mean()),
        },
    }
    cnt = true.map(n_train).fillna(0).to_numpy()
    m["buckets"] = {}
    for name, lo, hi in config.BUCKETS:
        sel = (cnt >= lo) & (cnt <= hi)
        if sel.any():
            m["buckets"][name] = {"n": int(sel.sum()), "top1_acc": float(hit1[sel].mean()),
                                  "top5_acc": float(hit5[sel].mean())}
    if "unmatched" in p.columns:
        m["llm_unmatched_rate"] = float(p["unmatched"].astype(bool).mean())
    return m


def metric_views(p: pd.DataFrame, dis_meta: pd.DataFrame) -> dict:
    seen = set(dis_meta.loc[dis_meta.n_train > 0, "disease"])
    views = {"full": p, "seen_only": p[p["true_disease"].isin(seen)]}
    if config.EVAL_SUBSET_CSV.exists():
        ids = set(pd.read_csv(config.EVAL_SUBSET_CSV)["case_id"])
        views["subset"] = p[p["case_id"].isin(ids)]
    overlap = config.DATA_PROC / "eval_train_overlap.csv"
    if overlap.exists():   # eval notes whose text also appears in training with a different label
        views["clean"] = p[~p["case_id"].isin(set(pd.read_csv(overlap)["case_id"]))]
    return {k: compute_metrics(v, dis_meta) for k, v in views.items()}


def category_confusion_plot(p, cats, path, title):
    plotting.setup()
    plt = plotting.plt
    cm = pd.crosstab(p["true_category"], p["pred_category"]).reindex(index=cats, columns=cats, fill_value=0)
    norm = cm.div(cm.sum(1).replace(0, 1), axis=0)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(norm.to_numpy(), cmap=plotting.BLUE_SEQ, vmin=0, vmax=1)
    ax.set_xticks(range(len(cats)), cats, rotation=70, ha="right", fontsize=7)
    ax.set_yticks(range(len(cats)), cats, fontsize=7)
    ax.grid(False)
    ax.set_xlabel("predicted category")
    ax.set_ylabel("true category")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.7, label="share of true-category notes")
    plotting.save(fig, path)


def save_system(name, preds, split="eval", tag=""):
    out = config.REPORTS / name
    out.mkdir(parents=True, exist_ok=True)
    dis_meta = load_diseases(seen_only=False)
    if split == "val":
        m = {"val": compute_metrics(preds, dis_meta)}
        write_json(m, out / "val_metrics.json")
    else:
        preds.to_csv(out / "predictions.csv", index=False)
        m = metric_views(preds, dis_meta)
        write_json(m, out / "metrics.json")
        _, cats, _ = label_space()
        category_confusion_plot(preds, cats, out / "category_confusion.png",
                                f"{name}: step-1 category confusion (row-normalised)")
    first = next(iter(m.values()))
    print(f"[{name}{tag}] n={first['n']}  category_acc={first['category_acc']:.3f}  "
          f"top1={first['top1_acc']:.3f}  top5={first['top5_acc']:.3f}  macroF1={first['macro_f1']:.3f}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["v1", "v2"])
    ap.add_argument("--model_dir", default=None, help="v2: folder of a trained model (models/v2/hier)")
    ap.add_argument("--preds", default=None, help="score an existing predictions CSV (e.g. v3)")
    ap.add_argument("--name", default=None, help="system name for --preds")
    ap.add_argument("--split", default="eval", choices=["eval", "val"])
    args = ap.parse_args()

    if args.preds:
        p = pd.read_csv(args.preds)
        save_system(args.name or "preds", p, split=args.split)
        return

    df = load_split(args.split)
    diseases, cats, _ = label_space()
    if args.model == "v1":
        from src.v1_classic import predict_scores
        systems = predict_scores(df["text"].tolist())
    elif args.model == "v2":
        from src.v2_bert import predict_scores
        systems = predict_scores(df["text"].tolist(), args.model_dir or str(config.MODELS / "v2" / "hier"))
    else:
        ap.error("give --model or --preds")
    for name, (p_cat, scores) in systems.items():
        save_system(name, scores_to_predictions(df, p_cat, scores, diseases, cats), split=args.split)


if __name__ == "__main__":
    main()
