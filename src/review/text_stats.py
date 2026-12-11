"""Review 3: note length, BERT token length, very short / uninformative notes, top terms per category.

Run:  python -m src.review.text_stats       (needs src.data)
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src import config, plotting
from src.data import load_split
from src.utils import md_table

plotting.setup()
plt = plotting.plt

SHORT_WORDS = 40


def bert_token_lengths(texts, model=config.BERT_MODEL):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model)
        return np.array([len(x) for x in tok(list(texts), add_special_tokens=True)["input_ids"]])
    except Exception as e:  # offline / tokenizer unavailable
        print(f"[text_stats] skipping BERT token lengths: {e}")
        return None


def run(outdir=config.REPORTS / "review") -> dict:
    splits = {s: load_split(s) for s in ["train", "val", "eval"]}
    md = ["## 3. Clinical note text\n"]
    rows = []
    for s, df in splits.items():
        w = df["text"].str.split().str.len()
        rows.append({"split": s, "notes": len(df), "mean words": w.mean(), "median": w.median(),
                     "p95": w.quantile(.95), "max": w.max(), f"< {SHORT_WORDS} words": int((w < SHORT_WORDS).sum())})
        df["words"] = w
    md.append(md_table(pd.DataFrame(rows).set_index("split"), floatfmt="{:.0f}"))

    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = splits["train"]["words"].clip(upper=1500)
    ax.hist(w, bins=60, color=plotting.SERIES[0], **plotting.bar_kw())
    ax.axvline(380, color=plotting.TEXT_2, lw=1, ls="--")
    ax.text(390, ax.get_ylim()[1] * 0.9, "about 512 BERT tokens", color=plotting.TEXT_2, fontsize=8)
    ax.set_xlabel("words per note (clipped at 1,500)")
    ax.set_ylabel("training notes")
    ax.set_title("Note length distribution (train)")
    plotting.save(fig, outdir / "note_length.png")
    md.append("\n![note length](note_length.png)\n")

    sample = splits["train"]["text"].sample(2000, random_state=config.SEED)
    lens = bert_token_lengths(sample)
    if lens is not None:
        md.append(f"BERT tokens ({config.BERT_MODEL.split('/')[-1]}, 2,000-note sample): median "
                  f"{int(np.median(lens))}, p95 {int(np.quantile(lens, .95))}; **{(lens > 512).mean():.0%} of notes "
                  f"exceed 512 tokens**, so v2 uses head+tail truncation (first {config.BERT_HEAD_TOKENS} tokens "
                  f"+ the end of the note).\n")

    short = splits["eval"][splits["eval"]["words"] < SHORT_WORDS].sample(
        min(5, (splits["eval"]["words"] < SHORT_WORDS).sum()), random_state=1)
    md.append(f"**Very short notes** often carry little diagnostic signal (follow-up remarks, treatment "
              f"details), which caps achievable accuracy. Eval examples (< {SHORT_WORDS} words):\n")
    md += [f"- *{r.text}* -> **{r.disease}**" for r in short.itertuples()]

    # top terms per category (mean TF-IDF of words within the category)
    tr = splits["train"]
    vec = TfidfVectorizer(stop_words="english", min_df=20, max_df=0.3, sublinear_tf=True,
                          token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]{2,}\b")
    X = vec.fit_transform(tr["text"])
    vocab = np.array(vec.get_feature_names_out())
    top = []
    for c in tr["category"].value_counts().index:
        m = np.asarray(X[(tr["category"] == c).to_numpy()].mean(axis=0)).ravel()
        top.append({"category": c, "top terms": ", ".join(vocab[np.argsort(-m)[:8]])})
    md.append("\n**Most characteristic words per category** (mean TF-IDF; a sanity check that categories are "
              "separable from text):\n")
    md.append(md_table(pd.DataFrame(top), index=False))
    return {"md": "\n".join(md)}


if __name__ == "__main__":
    print(run()["md"])
