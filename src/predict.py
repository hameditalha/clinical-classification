"""Diagnose a single clinical note: predicted category + top-5 diseases.

  python -m src.predict "A 4-year-old boy presented with ..."
  python -m src.predict --file note.txt --model v2 --model_dir models/v2/hier
  python -m src.predict --system v1-flat "..."
"""
import argparse

import numpy as np

from src.data import label_space


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?")
    ap.add_argument("--file")
    ap.add_argument("--model", choices=["v1", "v2"], default="v1")
    ap.add_argument("--model_dir", default="models/v2/hier")
    ap.add_argument("--system", default=None, help="e.g. v1-hier (default), v1-flat, v2-hier")
    a = ap.parse_args()
    text = open(a.file, encoding="utf-8").read() if a.file else a.text
    if not text:
        ap.error("give a note as text or --file")

    diseases, cats, dis2cat = label_space()
    if a.model == "v1":
        from src.v1_classic import predict_scores
        systems = predict_scores([text])
    else:
        from src.v2_bert import predict_scores
        systems = predict_scores([text], a.model_dir)
    hier = [s for s in systems if s.endswith("hier")]
    name = a.system or (hier[0] if hier else next(iter(systems)))
    if name not in systems:
        ap.error(f"--system must be one of {list(systems)}")
    p_cat, scores = systems[name]
    p_cat, scores = p_cat[0], scores[0]

    print(f"\nSystem: {name}\n\nStep 1: category")
    for i in np.argsort(-p_cat)[:3]:
        print(f"  {p_cat[i]:6.1%}  {cats[i]}")
    print("\nStep 2: top-5 diseases")
    total = scores.sum()
    for r, i in enumerate(np.argsort(-scores)[:5], 1):
        print(f"  {r}. {diseases[i]:<60} [{cats[dis2cat[i]]}]  score {scores[i] / total:.1%}")


if __name__ == "__main__":
    main()
