# Hierarchical rare-disease diagnosis from clinical case notes

Semester project. Given a free-text clinical case description, predict the **rare disease** behind it
(1,393 possible diseases). The project tests whether a **2-step hierarchy** helps. The hierarchy predicts
the diagnostic **category** (an ICD-10 chapter or congenital block) first and then the **disease** within
it. Three model families, from classic ML to a large language model, are built and compared on the same
data with the same evaluation code.

| Version | Model | Training | Where it runs |
|---|---|---|---|
| **v1** | TF-IDF + linear models | supervised | Docker, CPU (~25 min) |
| **v2** | Fine-tuned BiomedBERT (shared encoder + category head + disease head) | supervised | Training: Google Colab GPU. Evaluation: Colab or local CPU |
| **v3** | Zero-shot LLM (Qwen2.5-7B-Instruct, 4-bit), prompted with the same 2 steps | none | Google Colab GPU |

v1 and v2 each also have a **flat** control (a direct 1,393-way disease classifier), to measure what the
hierarchy adds.

The full write-up (method details, discussion, limitations) is in **[docs/REPORT.md](docs/REPORT.md)**.

## Contents

1. [Results](#1-results)
2. [Data review](#2-data-review)
3. [How it works](#3-how-it-works)
4. [Repository layout](#4-repository-layout)
5. [Setup](#5-setup)
6. [Running the pipeline](#6-running-the-pipeline)
7. [Running on Google Colab (v2 and v3)](#7-running-on-google-colab-v2-and-v3)
8. [Alternative v3 backend (no GPU)](#8-alternative-v3-backend-no-gpu)
9. [Diagnosing a single note](#9-diagnosing-a-single-note)
10. [Evaluation](#10-evaluation)
11. [Troubleshooting](#11-troubleshooting)
12. [Next steps](#12-next-steps)

---

## 1. Results

Fixed 1,000-note evaluation subset, the only set all three versions were run on:

| System | Category acc (step 1) | Top-1 | Top-5 | Macro-F1 |
|---|---|---|---|---|
| v1-flat | 0.581 | 0.426 | 0.726 | 0.340 |
| v1-hier | 0.602 | 0.381 | 0.706 | 0.307 |
| v1-hier-hard | 0.602 | 0.372 | 0.534 | 0.293 |
| **v2-flat** | **0.679** | **0.489** | **0.765** | **0.428** |
| v2-hier | 0.657 | 0.457 | 0.760 | 0.393 |
| v2-hier-hard | 0.657 | 0.447 | 0.606 | 0.380 |
| v3-llm (zero-shot Qwen2.5-7B) | 0.368 | 0.223 | 0.290 | 0.199 |

Full evaluation set (6,915 notes, v1 and v2 only):

| System | Category acc | Top-1 | Top-5 | Macro-F1 | Top-1 on `clean` view* |
|---|---|---|---|---|---|
| v1-flat | 0.607 | 0.423 | 0.702 | 0.278 | 0.604 |
| v1-hier | 0.615 | 0.385 | 0.687 | 0.268 | 0.567 |
| **v2-flat** | **0.686** | **0.471** | **0.738** | **0.348** | **0.652** |
| v2-hier | 0.673 | 0.460 | 0.721 | 0.325 | 0.631 |
| v2-hier-hard | 0.673 | 0.453 | 0.608 | 0.316 | 0.620 |

\* `clean` drops the evaluation notes affected by the label noise described in [section 2.4](#24-label-noise-the-key-finding).

**Key findings**

- **Fine-tuned BERT (v2) is the best model.** It beats TF-IDF on every metric, most of all on rare
  diseases (tail Top-1 0.264 vs 0.075).
- **The flat model beats the hierarchy** in both v1 and v2. A third or more of the notes get the wrong
  category at step 1, and those errors carry through to step 2. Hard routing makes this worse, especially
  for Top-5.
- **The zero-shot LLM fails mainly at step 1.** It puts 59% of notes in the wrong category. When the
  category is right, it picks the right disease about 61% of the time, close to v2's roughly 70%. It
  doesn't know the dataset's ICD-based category convention.
- **Label noise caps every model.** With the noisy notes removed, Top-1 rises by about 18 points for all
  models, and their ranking stays the same.

![subset metrics](reports/comparison/subset_metrics.png)

All tables, plots and qualitative examples: [reports/comparison/comparison.md](reports/comparison/comparison.md).

---

## 2. Data review

Before any model was trained, the data was reviewed (`python -m src.review.make_report`). The full
generated report, with all tables, is in [reports/review/data_review.md](reports/review/data_review.md).
The main findings shaped the design.

### 2.1 Dataset

**[Evaluate LLMs for Rare disease diagnosis](https://www.kaggle.com/datasets/joetheguide/evaluate-llms-for-rare-disease-diagnosis)**
(Kaggle, by Joetheguide, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). It is an
extracted and cleaned version of anonymized clinical cases from **ZebraMap**, a rare-disease case
repository; credit for collecting and creating the cases goes to the ZebraMap authors. The data is not
included in this repository. The reports quote a few short note excerpts as examples, under the same
licence.

| File | Notes | Use |
|---|---|---|
| `train_split_50k_cases.csv` | 50,594 | split 90/10 into train (45,550) and validation (5,044), seed 42 |
| `evaluation.csv` | 6,915 | final scores only; a fixed random 1,000-note subset is the common test set for v1/v2/v3 |

Each note has the disease name and, where available, synonyms and ICD-10, ICD-11, OMIM, GARD and UMLS
codes. There are no missing texts or labels and no duplicate rows. ICD-10 is missing for about 10% of
notes, which matters for building categories (2.3).

### 2.2 Long-tailed labels

- **1,393 diseases** in training. Cases per disease: min 1, median 11, mean 36, max 810.
- **656 diseases (47%) have fewer than 10 training cases**; 158 have exactly one.
- The 10 most frequent diseases hold 10.6% of all training cases.
- 26 evaluation diseases (28 notes, 0.4%) never appear in training. They count as errors for every
  trained model, so a `seen_only` score is also reported.

This is why the evaluation reports **macro-F1** and **accuracy by frequency bucket**, not only accuracy.

![long tail](reports/review/long_tail.png)

### 2.3 Building the step-1 categories

The dataset has no category label, so one was built from the ICD codes (`src/categories.py`):

- the **ICD-10 chapter** of the disease (Neoplasms, Infectious & parasitic, Nervous system, ...);
- the large congenital chapter (Q) is split into its **blocks** (Congenital: circulatory system, ...);
- fallbacks for diseases without ICD-10: the ICD-11 chapter (43 diseases), or a manual ICD-10 mapping
  (19 diseases);
- groups with fewer than 5 diseases are merged into "Other".

The result is **26 categories**, from Neoplasms (134 diseases, 11.8k training cases) to Congenital:
urinary system (8 diseases, 50 cases). The most characteristic words per category differ clearly (e.g.
*tumor, chemotherapy, biopsy* for Neoplasms and *fever, infection, pcr* for Infectious), which suggests
the categories can be learned from the text.

![categories](reports/review/categories.png)

### 2.4 Label noise: the key finding

A leakage check compared every validation and evaluation note with its nearest training note:

| Split | Notes | Exact copies of a training note | ...with the same disease label |
|---|---|---|---|
| validation | 5,044 | 1 | - |
| evaluation | 6,915 | **2,332 (33.8%)** | **14** |

A third of the evaluation notes have exactly the same text as a training note, but almost all of them
carry a **different** disease. This is not leakage that would inflate the scores. It is **label noise**:
the same case text is attached to different, often unrelated, diseases. A model that learned the training
label is scored wrong on these notes. All results are therefore also reported on a **`clean` view** that
drops them.

### 2.5 Note length

| Split | Median words | p95 | Notes under 40 words |
|---|---|---|---|
| train | 278 | 882 | 1,437 |
| eval | 264 | 866 | 221 |

- **39% of notes are longer than BERT's 512-token limit**, so v2 keeps the first 128 tokens plus the end
  of the note (head+tail truncation).
- Very short notes often carry no diagnostic signal at all (e.g. a sentence about patient consent), which
  caps the achievable accuracy.

![note length](reports/review/note_length.png)

---

## 3. How it works

```
                      ┌──────────────────────┐
  clinical note ───►  │ step 1: category     │  P(category | note)          26 categories
                      └──────────┬───────────┘
                                 ▼
                      ┌──────────────────────┐
                      │ step 2: disease      │  P(disease | note, category)  diseases of that category
                      └──────────┬───────────┘
                                 ▼
          soft routing:  score(d) = P(cat(d)) × P(d | cat(d))   → ranking over all 1,393 diseases
          hard routing:  rank only diseases in the single most likely category
          flat control:  one classifier over all 1,393 diseases (no step 1)
```

- **hier (soft):** every disease keeps a score, so a step-1 mistake can be recovered if the right category
  still has a reasonable probability.
- **hier-hard:** the classic pipeline. If step 1 is wrong, the right disease cannot be ranked at all,
  which is why its Top-5 is much lower.
- **v1:** word 1-2-gram TF-IDF (100k features). Step 1 is a logistic regression; step 2 is one SGD logistic
  model per category; the flat control is one SGD model. Hyper-parameters are tuned on validation.
- **v2:** `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, 512 tokens (head+tail), 4
  epochs, batch size 16, AdamW (encoder 3e-5, heads 1e-3), fp16 on a T4. The hier variant trains its
  disease head only over the diseases of the gold category.
- **v3:** two prompts per note: the note plus the 26 categories, then the note plus that category's
  disease list, asking for the top 5 as JSON. Answers are mapped to dataset labels (exact, normalised,
  synonym, then fuzzy match). v3 behaves like hard routing.

---

## 4. Repository layout

```
clinical-classification/
├── src/
│   ├── config.py           paths, seeds, default hyper-parameters
│   ├── data.py             cleaning, train/val split, label space, eval subset
│   ├── categories.py       ICD codes -> 26 step-1 categories
│   ├── review/             data review scripts (make_report.py builds the full report)
│   ├── features.py         TF-IDF features (v1)
│   ├── hierarchy.py        soft / hard routing, shared by v1 and v2
│   ├── v1_classic.py       v1: TF-IDF + linear models
│   ├── v2_bert.py          v2: fine-tuned BiomedBERT
│   ├── v3_llm.py           v3: zero-shot LLM (Hugging Face or OpenRouter backend)
│   ├── llm_prompts.py      v3 prompts, JSON parsing, label matching
│   ├── evaluate.py         one evaluation for every system
│   ├── compare.py          builds reports/comparison/
│   ├── predict.py          diagnose a single note
│   ├── plotting.py, utils.py
├── notebooks/
│   ├── colab_v2_train.ipynb    v2 training + evaluation on a Colab GPU
│   └── colab_v3_llm.ipynb      v3 run + evaluation on a Colab GPU
├── reports/                generated: data review, per-system metrics/predictions, comparison
├── docs/REPORT.md          project write-up
├── data/                   not in git: raw/ (download) and processed/ (generated)
├── models/                 not in git: trained models
├── Dockerfile, docker-compose.yml, requirements.txt, requirements-colab.txt
```

`data/`, `models/`, `.cache/` and `.env` are git-ignored. Each v2 model is about 420 MB, over GitHub's
file-size limit.

---

## 5. Setup

**Prerequisites:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) and Git. Nothing
else needs to be installed on your machine: Python and all libraries live in the Docker image. For v2
training and v3 you also need a Google account (Colab + Drive).

```bash
git clone https://github.com/talhahamedi/clinical-classification.git
cd clinical-classification
docker compose build          # CPU-only PyTorch + requirements.txt, takes a few minutes
```

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/joetheguide/evaluate-llms-for-rare-disease-diagnosis)
(a free Kaggle account is needed) and place the two CSV files here:

```
data/raw/train_split_50k_cases.csv
data/raw/evaluation.csv
```

All commands below run inside the container:

```bash
docker compose run --rm app python -m src.<module> [options]
```

The project folder is mounted at `/app`, so outputs appear directly in your local `data/`, `models/` and
`reports/`. Hugging Face downloads are cached in `.cache/`.

---

## 6. Running the pipeline

Run the steps in order. Prefix every command with `docker compose run --rm app`.

| # | Step | Command | Output | Time |
|---|---|---|---|---|
| 1 | Clean + split data, build categories | `python -m src.data` | `data/processed/` | ~1 min |
| 2 | Show the category table | `python -m src.categories` | console | seconds |
| 3 | **Data review** | `python -m src.review.make_report` | `reports/review/` | a few min |
| 4 | Train v1 | `python -m src.v1_classic` (`--no_tune` for a quick run) | `models/v1/` | ~25 min |
| 5 | Evaluate v1 | `python -m src.evaluate --model v1` | `reports/v1-*/` | a few min |
| 6 | v2 smoke test | `python -m src.v2_bert --variant hier --subset 300 --max_steps 5 --bs 4 --max_len 128 --out models/v2/smoke` | - | ~1 min |
| 7 | Train v2 | Colab, see [section 7](#7-running-on-google-colab-v2-and-v3) | `models/v2/hier`, `models/v2/flat` | ~2 h per variant on a T4 |
| 8 | Evaluate v2 | `python -m src.evaluate --model v2 --model_dir models/v2/hier`, then `.../flat` | `reports/v2-*/` | minutes on a GPU; ~1-1.5 h per model on CPU |
| 9 | v3 dry run (no model) | `python -m src.v3_llm --dry_run --n 5` | console | seconds |
| 10 | Run + evaluate v3 | Colab, see [section 7](#7-running-on-google-colab-v2-and-v3) | `reports/v3-llm/` | ~1-2 h on a T4 |
| 11 | **Compare all systems** | `python -m src.compare` | `reports/comparison/` | seconds |

Notes:

- Steps 1-3 must run locally before the Colab steps, so that all versions use exactly the same split and
  label space.
- `python -m src.compare` uses whatever systems exist in `reports/`, so it can be run at any stage.
- The review scripts can also be run on their own: `src.review.inspect_raw`, `src.review.label_stats`,
  `src.review.text_stats`, `src.review.leakage`.
- Add `--split val` to `src.evaluate` to score on the validation split instead (for development).

---

## 7. Running on Google Colab (v2 and v3)

1. Run pipeline steps 1-3 locally, so `data/processed/` exists.
2. Upload the project folder to Google Drive as **`MyDrive/clinical-classification`**. It needs at least
   `src/`, `data/` (raw and processed) and `requirements-colab.txt`.
3. Open the notebook in Colab: **File → Upload notebook**, or open it from Drive.
4. **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.

**`notebooks/colab_v2_train.ipynb`** runs a 1-minute smoke test, then trains v2-hier and v2-flat (4 epochs
each) and evaluates both. The models go to `MyDrive/clinical-classification/models/v2/`, the reports to
`.../reports/v2-*/`.

**`notebooks/colab_v3_llm.ipynb`** runs an 8-note check (look at the `top1` column: it should mostly be
disease names, not blanks), then the full 1,000-note run, then the evaluation. Predictions are saved after
every batch, so if Colab disconnects, re-run all cells and it resumes where it stopped.

5. Copy the results back into the local project:
   - `models/v2/hier/` and `models/v2/flat/` → `models/v2/` (only needed for local evaluation or `src.predict`)
   - `reports/v2-hier/`, `reports/v2-hier-hard/`, `reports/v2-flat/`, `reports/v3-llm/` → `reports/`
6. Run `python -m src.compare` locally.

If no GPU is available, v2 *evaluation* (not training) also works on CPU in Docker (step 8). Qwen 7B is not
practical on CPU; use a GPU or the hosted backend below.

---

## 8. Alternative v3 backend (no GPU)

`src/v3_llm.py` can also call a hosted model through [OpenRouter](https://openrouter.ai). The prompts,
label matching, output file and resume behaviour stay the same. Put the key in a **`.env`** file in the
project root; it is git-ignored and Docker Compose loads it automatically:

```
OPENROUTER_API_KEY=sk-or-...
```

```bash
# pick a ":free" model on openrouter.ai/models
docker compose run --rm app python -m src.v3_llm --backend openrouter --model nvidia/nemotron-3-ultra-550b-a55b:free --n 5
```

Drop `--n 5` for the full 1,000-note subset (about 2,000 requests), then score it:

```bash
docker compose run --rm app python -m src.evaluate --preds reports/v3-llm/predictions.csv --name v3-llm
```

- OpenRouter's free tier allows 50 requests a day, or 1,000 a day after a one-time $10 credit purchase.
  When the daily limit is hit, the run saves its progress and stops; run it again the next day.
- Free models are often reasoning models and can take 30-60 s per request.
- The reported v3 results use Qwen on Colab, not this backend. A hosted model is a different model, so
  name it in any write-up.

---

## 9. Diagnosing a single note

```bash
docker compose run --rm app python -m src.predict "A 4-year-old boy presented with recurrent fevers, ..."
docker compose run --rm app python -m src.predict --file note.txt --model v2 --model_dir models/v2/flat
docker compose run --rm app python -m src.predict --system v1-flat "..."
```

The output shows the top-3 categories with probabilities and the top-5 diseases. v1 needs `models/v1/`,
and v2 needs a downloaded model folder.

---

## 10. Evaluation

Defined once in `src/evaluate.py` and used for every system, from a common predictions format
(`case_id, true_disease, true_category, pred_category, top1..top5`):

- **Step 1:** category accuracy, category macro-F1, category confusion matrix (`category_confusion.png`)
- **End-to-end:** disease Top-1 / Top-5 accuracy, macro-F1, weighted-F1
- **Error decomposition:** wrong category vs. right category but wrong disease
- **Long tail:** Top-1 by how often the true disease occurs in training (tail <10, mid 10-100, head >100)
- **Views:** `full` (6,915 notes); `subset` (the fixed 1,000, the fair v1/v2/v3 comparison); `seen_only`
  (diseases present in training); `clean` (label-noise notes removed)

Each system gets `reports/<system>/predictions.csv`, `metrics.json` and `category_confusion.png`.

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `failed to connect to the docker API` | Start Docker Desktop and wait until it says it is running. |
| `label space changed since this model was trained` | `data/processed/` differs from the one the model was trained with. Use the same `data/processed/` on Colab and locally. |
| Colab: no GPU available | Wait for the GPU quota to reset, use Kaggle Notebooks (free T4), or use a hosted v3 backend (section 8). v2 evaluation also works on CPU. |
| v3: many blank `top1` values | The model's answers are not being parsed. Check the `raw_diseases` column; for reasoning models the token limit may be too low. |
| OpenRouter `HTTP 429 ... temporarily rate-limited` | The free model is overloaded upstream. The script backs off and retries; otherwise try another `:free` model. |
| OpenRouter stops with "daily quota reached" | Free-tier daily limit. Run the same command the next day; it resumes. |

---

## 12. Next steps

- **Few-shot step 1 for v3:** list example diseases under each category in the step-1 prompt, so the LLM
  learns the dataset's category convention, its main weakness.
- **Soft routing for v3:** ask for the top-2 or top-3 categories and pool their diseases in step 2.
- **Longer context for v2:** a long-document encoder, or pooling over chunks of long notes.
- **Clean the training labels:** remove or relabel training notes duplicated with conflicting labels, then
  retrain.
- **Repeated runs** with different seeds, for confidence intervals on the close comparisons.

See [docs/REPORT.md](docs/REPORT.md) for the full discussion and limitations.
