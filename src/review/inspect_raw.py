"""Review 1: raw file inspection: schema, nulls, duplicates, label conflicts, encoding problems.

Run:  python -m src.review.inspect_raw
"""
import pandas as pd
from ftfy import fix_text

from src import config
from src.data import load_raw
from src.utils import md_table as _md_table


def inspect(name, df):
    res = {"name": name, "rows": len(df), "columns": len(df.columns) - 1}
    nulls = df.drop(columns="case_id").isna().sum()
    empty = df.drop(columns="case_id").apply(lambda s: s.astype(str).str.strip().eq("").sum())
    res["nulls"] = pd.DataFrame({"null": nulls, "empty_string": empty,
                                 "null_%": (100 * nulls / len(df)).round(2)})
    res["dup_rows"] = int(df.drop(columns="case_id").duplicated().sum())
    res["dup_texts"] = int(df["text"].duplicated().sum())
    per_text = df.dropna(subset=["text"]).groupby("text")["disease"].nunique()
    res["texts_with_conflicting_labels"] = int((per_text > 1).sum())
    fixed_dis = df["disease"].dropna().map(fix_text)
    changed = df["disease"].dropna() != fixed_dis
    res["mojibake_disease_rows"] = int(changed.sum())
    res["mojibake_examples"] = sorted(
        set(zip(df["disease"].dropna()[changed], fixed_dis[changed])))[:8]
    sample = df["text"].dropna().sample(min(3000, len(df)), random_state=0)
    res["mojibake_text_rate_%"] = round(100 * (sample != sample.map(fix_text)).mean(), 2)
    return res


def run(outdir=None) -> dict:
    results = [inspect("train", load_raw(config.TRAIN_CSV)), inspect("eval", load_raw(config.EVAL_CSV))]
    md = ["## 1. Raw file inspection\n"]
    md.append("| file | rows | columns | duplicate rows | duplicate texts | texts with >1 label "
              "| disease names with encoding errors | notes changed by encoding fix (sample) |")
    md.append("|---|---|---|---|---|---|---|---|")
    for r in results:
        md.append(f"| {r['name']} | {r['rows']:,} | {r['columns']} | {r['dup_rows']:,} | {r['dup_texts']:,} "
                  f"| {r['texts_with_conflicting_labels']:,} | {r['mojibake_disease_rows']:,} "
                  f"| {r['mojibake_text_rate_%']}% |")
    for r in results:
        md.append(f"\n**Missing values: {r['name']}**\n")
        md.append(_md_table(r["nulls"]))
        if r["mojibake_examples"]:
            md.append(f"\nEncoding fixes applied with `ftfy` ({r['name']}), examples:\n")
            md += [f"- `{a}` -> `{b}`" for a, b in r["mojibake_examples"]]
    return {"md": "\n".join(md), "results": results}


if __name__ == "__main__":
    print(run()["md"])
