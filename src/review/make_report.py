"""Run every data-review step and write reports/review/data_review.md (+ figures).

Run:  python -m src.review.make_report       (needs src.data)
"""
import json
from datetime import date

from src import config
from src.review import inspect_raw, label_stats, leakage, text_stats


def main():
    out = config.REPORTS / "review"
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((config.DATA_PROC / "summary.json").read_text())
    sections = [
        f"# Data review: rare-disease clinical case notes\n\n_Generated {date.today()} by "
        f"`python -m src.review.make_report`._\n",
        "**Processed data**: " + ", ".join(f"{k.replace('_', ' ')}: {v:,}" for k, v in summary.items()) + "\n",
    ]
    for name, mod in [("raw inspection", inspect_raw), ("labels", label_stats),
                      ("text", text_stats), ("leakage", leakage)]:
        print(f"[review] {name} ...", flush=True)
        sections.append(mod.run(out)["md"])
    path = out / "data_review.md"
    path.write_text("\n\n".join(sections), encoding="utf-8")
    print(f"[review] wrote {path}")


if __name__ == "__main__":
    main()
