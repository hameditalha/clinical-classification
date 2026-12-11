"""Review 2: label distribution (diseases + categories), long tail, unseen eval diseases, ICD coverage.

Run:  python -m src.review.label_stats       (needs src.data)
"""
import numpy as np
import pandas as pd

from src import config, plotting
from src.categories import MANUAL_ICD10, OTHER, icd10_category, icd11_category
from src.utils import md_table

plotting.setup()
plt = plotting.plt


def run(outdir=config.REPORTS / "review") -> dict:
    d = pd.read_csv(config.DISEASES_CSV)
    seen = d[d.n_train > 0]
    counts = seen["n_train"].sort_values(ascending=False).to_numpy()
    md = ["## 2. Labels: diseases and categories\n"]

    # long-tail
    buckets = pd.cut(seen["n_train"], [0, 1, 4, 9, 50, 100, 10**6],
                     labels=["1", "2-4", "5-9", "10-50", "51-100", ">100"])
    bt = buckets.value_counts().sort_index().rename("diseases").to_frame()
    bt["train cases"] = seen.groupby(buckets, observed=False)["n_train"].sum()
    md.append(f"- **{len(seen):,} diseases** in training data; cases per disease: min {counts.min()}, "
              f"median {int(np.median(counts))}, mean {counts.mean():.1f}, max {counts.max()}.")
    top10_share = counts[:10].sum() / counts.sum()
    md.append(f"- The 10 most frequent diseases hold {top10_share:.1%} of all training cases; "
              f"{(counts < 10).sum():,} diseases ({(counts < 10).mean():.0%}) have fewer than 10 cases.")
    md.append("\n**Diseases by number of training cases**\n")
    md.append(md_table(bt.rename_axis("cases per disease")))

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(np.arange(1, len(counts) + 1), counts, color=plotting.SERIES[0], lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("disease rank (most to least frequent)")
    ax.set_ylabel("training cases (log)")
    ax.set_title("Long-tailed label distribution")
    plotting.save(fig, outdir / "long_tail.png")
    md.append("\n![long tail](long_tail.png)\n")

    # categories
    cat = (seen.groupby("category").agg(diseases=("disease", "size"), train_cases=("n_train", "sum"))
               .sort_values("train_cases"))
    ev_cases = d.groupby("category")["n_eval"].sum()
    cat["eval_cases"] = ev_cases.reindex(cat.index).fillna(0).astype(int)
    fig, ax = plt.subplots(figsize=(8, 0.28 * len(cat) + 1))
    ax.barh(cat.index, cat["train_cases"], color=plotting.SERIES[0], height=0.7, **plotting.bar_kw())
    for y, (v, nd) in enumerate(zip(cat["train_cases"], cat["diseases"])):
        ax.text(v, y, f"  {v:,} cases / {nd} diseases", va="center", fontsize=8, color=plotting.TEXT_2)
    ax.set_xlabel("training cases")
    ax.set_title(f"Step-1 categories ({len(cat)}): training cases per category")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, cat["train_cases"].max() * 1.35)
    plotting.save(fig, outdir / "categories.png")
    md.append(f"\n**Step-1 categories ({len(cat)})**: ICD-10 chapter, with the congenital chapter (Q) split "
              f"into blocks; groups with < {config.MIN_DISEASES_PER_CATEGORY} diseases merged into '{OTHER}'.\n")
    md.append(md_table(cat.sort_values("train_cases", ascending=False)))
    md.append("\n![categories](categories.png)\n")

    # ICD coverage
    src10 = d.apply(lambda r: icd10_category(r["icd10"]) is not None, axis=1)
    src11 = d.apply(lambda r: icd10_category(r["icd10"]) is None and icd11_category(r["icd11"]) is not None, axis=1)
    manual = d.apply(lambda r: not src10[r.name] and not src11[r.name] and r["disease"] in MANUAL_ICD10, axis=1)
    md.append("**ICD coverage (all diseases)**: "
              f"category from ICD-10: {src10.sum():,}; ICD-11 fallback: {src11.sum():,}; "
              f"manual ICD-10 mapping (no code in dataset): {manual.sum():,}; still no code: {(~src10 & ~src11 & ~manual).sum():,}; final '{OTHER}' category: "
              f"{(d.category == OTHER).sum():,}.\n")

    # unseen eval diseases
    unseen = d[(d.n_train == 0) & (d.n_eval > 0)].sort_values("n_eval", ascending=False)
    n_ev = d["n_eval"].sum()
    md.append(f"**Evaluation diseases not present in training**: {len(unseen)} diseases, "
              f"{unseen.n_eval.sum():,} eval cases ({unseen.n_eval.sum() / n_ev:.1%}). No trained model can "
              f"predict these; they count as errors and a 'seen-only' score is also reported.\n")
    if len(unseen):
        md.append(md_table(unseen[["disease", "category", "n_eval"]].head(15), index=False))
    return {"md": "\n".join(md)}


if __name__ == "__main__":
    print(run()["md"])
