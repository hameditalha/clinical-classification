"""Compare all evaluated systems -> reports/comparison/comparison.md (+ CSVs, charts).

  View A: v1 vs v2 on the full evaluation set (6.9k notes)
  View B: v1 vs v2 vs v3 on the same fixed 1,000-note subset (the fair 3-way comparison)

Run:  python -m src.compare        (after src.evaluate has been run for each system)
"""
import json

import numpy as np
import pandas as pd

from src import config, plotting
from src.data import load_split
from src.utils import md_table

SYSTEMS = ["v1-flat", "v1-hier", "v1-hier-hard", "v2-flat", "v2-hier", "v2-hier-hard", "v3-llm"]
MAIN = ["v1-flat", "v1-hier", "v2-flat", "v2-hier", "v3-llm"]
METRICS = {"category_acc": "Category acc (step 1)", "top1_acc": "Top-1 acc", "top5_acc": "Top-5 acc",
           "macro_f1": "Macro-F1", "weighted_f1": "Weighted-F1"}
OUT = config.REPORTS / "comparison"

plotting.setup()
plt = plotting.plt


def load_metrics():
    out = {}
    for s in SYSTEMS:
        f = config.REPORTS / s / "metrics.json"
        if f.exists():
            out[s] = json.loads(f.read_text())
    return out


def table(metrics, view, systems):
    rows = {}
    for s in systems:
        m = metrics.get(s, {}).get(view)
        if m and m.get("n"):
            rows[s] = {"n": m["n"], **{v: m[k] for k, v in METRICS.items()}}
    return pd.DataFrame(rows).T


def is_full(m):
    return m["full"]["n"] > config.EVAL_SUBSET_N * 2      # v3 only covers the subset


def grouped_bars(df, path, title):
    sys_ = [s for s in MAIN if s in df.index]
    mets = ["Category acc (step 1)", "Top-1 acc", "Top-5 acc", "Macro-F1"]
    x = np.arange(len(mets))
    w = 0.8 / len(sys_)
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, s in enumerate(sys_):
        vals = df.loc[s, mets].astype(float).to_numpy()
        ax.bar(x + (i - (len(sys_) - 1) / 2) * w, vals, w, label=s, color=plotting.SYSTEM_COLORS[s],
               **plotting.bar_kw())
    best = df.loc[sys_, mets].astype(float).max()
    for j, m in enumerate(mets):
        ax.text(x[j], best[m] + 0.02, f"best {best[m]:.2f}", ha="center", fontsize=8, color=plotting.TEXT_2)
    ax.set_xticks(x, mets)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title(title)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(sys_), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    plotting.save(fig, path)


def error_bars(metrics, view, path):
    sys_ = [s for s in MAIN if s in metrics and view in metrics[s]]
    parts = [("correct", "correct"), ("right_category_wrong_disease", "right category, wrong disease"),
             ("wrong_category", "wrong category")]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(sys_) + 1.2))
    left = np.zeros(len(sys_))
    for i, (k, label) in enumerate(parts):
        v = np.array([metrics[s][view]["errors"][k] for s in sys_])
        ax.barh(sys_, v, left=left, color=plotting.SERIES[i], label=label, height=0.6, **plotting.bar_kw())
        for y, (l, val) in enumerate(zip(left, v)):
            if val > 0.06:
                ax.text(l + val / 2, y, f"{val:.0%}", ha="center", va="center", fontsize=8, color="white")
        left += v
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of notes (Top-1 prediction)")
    ax.set_title("Where do the errors come from? (step 1 vs step 2)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.25))
    plotting.save(fig, path)


def bucket_table(metrics, view, systems):
    rows = {}
    for s in systems:
        b = metrics.get(s, {}).get(view, {}).get("buckets", {})
        rows[s] = {f"{k} (n={v['n']})": v["top1_acc"] for k, v in b.items()}
    return pd.DataFrame(rows).T


def bucket_chart(bt, path):
    sys_ = [s for s in MAIN if s in bt.index]
    cols = [c for c in bt.columns if not c.startswith("unseen")]
    x = np.arange(len(cols))
    w = 0.8 / len(sys_)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for i, s in enumerate(sys_):
        ax.bar(x + (i - (len(sys_) - 1) / 2) * w, bt.loc[s, cols].astype(float), w, label=s,
               color=plotting.SYSTEM_COLORS[s], **plotting.bar_kw())
    ax.set_xticks(x, cols)
    ax.set_ylabel("Top-1 accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy by disease frequency in training data (subset)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=len(sys_), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    plotting.save(fig, path)


def disagreements(k=3):
    names = ["v1-hier", "v2-hier", "v3-llm"]
    preds = {}
    for s in names:
        f = config.REPORTS / s / "predictions.csv"
        if f.exists():
            preds[s] = pd.read_csv(f).set_index("case_id")
    if len(preds) < 2:
        return ""
    ids = set.intersection(*[set(p.index) for p in preds.values()])
    ids &= set(pd.read_csv(config.EVAL_SUBSET_CSV)["case_id"])
    ids = sorted(ids)
    ev = load_split("eval").set_index("case_id")
    hit = pd.DataFrame({s: p.loc[ids, "top1"] == p.loc[ids, "true_disease"] for s, p in preds.items()})
    md = ["## Qualitative examples: where the models disagree\n"]
    for s in preds:
        others = [o for o in preds if o != s]
        sel = hit.index[hit[s] & ~hit[others].any(axis=1)]
        md.append(f"**Only {s} correct**: {len(sel)} notes. Examples:\n")
        for cid in list(sel[:k]):
            t = ev.loc[cid, "text"]
            md.append(f"- *{t[:300]}{'...' if len(t) > 300 else ''}*  \n  true: **{ev.loc[cid, 'disease']}**; "
                      + "; ".join(f"{o}: {preds[o].loc[cid, 'top1']}" for o in others))
        md.append("")
    return "\n".join(md)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    metrics = load_metrics()
    if not metrics:
        raise SystemExit("no reports/<system>/metrics.json found; run src.evaluate first")
    full_sys = [s for s in SYSTEMS if s in metrics and is_full(metrics[s])]
    md = ["# Model comparison: hierarchical rare-disease diagnosis\n",
          "Systems: **v1** = TF-IDF + linear models, **v2** = fine-tuned BiomedBERT, **v3** = zero-shot "
          f"open-source LLM ({config.LLM_MODEL}). *flat* = direct disease classifier (control); *hier* = "
          "category -> disease with soft routing; *hier-hard* = only diseases in the predicted category.\n"]

    a = table(metrics, "full", full_sys)
    if len(a):
        a.to_csv(OUT / "comparison_full.csv")
        md += ["## A. Full evaluation set (v1 vs v2)\n", md_table(a)]
        extra = pd.DataFrame({
            "Top-1 (seen diseases only)": {s: metrics[s]["seen_only"]["top1_acc"] for s in full_sys},
            "Top-1 (clean: train-overlap notes removed)": {s: metrics[s].get("clean", {}).get("top1_acc", np.nan)
                                                for s in full_sys}})
        md += ["\nRobustness views:\n", md_table(extra)]

    b = table(metrics, "subset", [s for s in SYSTEMS if s in metrics])
    if len(b):
        b.to_csv(OUT / "comparison_subset.csv")
        md += [f"\n## B. Fixed {config.EVAL_SUBSET_N}-note subset (v1 vs v2 vs v3)\n", md_table(b)]
        if "v3-llm" in metrics and "llm_unmatched_rate" in metrics["v3-llm"]["subset"]:
            md.append(f"\nv3 answers that could not be mapped to a dataset disease: "
                      f"{metrics['v3-llm']['subset']['llm_unmatched_rate']:.1%} (counted as wrong).")
        grouped_bars(b, OUT / "subset_metrics.png", f"v1 vs v2 vs v3 on the {config.EVAL_SUBSET_N}-note subset")
        md.append("\n![subset metrics](subset_metrics.png)\n")

        err = pd.DataFrame({s: metrics[s]["subset"]["errors"] for s in b.index}).T
        md += ["## Error decomposition (subset)\n",
               "Is the Top-1 error caused by step 1 (wrong category) or step 2 (right category, wrong disease)?\n",
               md_table(err)]
        error_bars(metrics, "subset", OUT / "error_decomposition.png")
        md.append("\n![errors](error_decomposition.png)\n")

        bt = bucket_table(metrics, "subset", list(b.index))
        md += ["## Long tail (subset): Top-1 accuracy by training frequency of the true disease\n", md_table(bt)]
        bucket_chart(bt, OUT / "long_tail_accuracy.png")
        md.append("\n![long tail](long_tail_accuracy.png)\n")

    md.append(disagreements())
    md.append("\n**Caveats**: eval diseases that never occur in training count as errors for every model. v3 "
              "may have seen these case descriptions (or their source publications) during pre-training (possible contamination). "
              "v3 has no calibrated probabilities, so it is compared on accuracy/F1 only.")
    (OUT / "comparison.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:12]))
    print(f"\n[compare] wrote {OUT / 'comparison.md'}")


if __name__ == "__main__":
    main()
