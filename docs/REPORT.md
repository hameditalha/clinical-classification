# Hierarchical rare-disease diagnosis from clinical case notes: project report

## 1. Problem

Given a free-text clinical case description, predict the **rare disease**
behind it. The label space is large (**1,393 diseases**) and very unbalanced: almost half of the
diseases have fewer than 10 training examples.

The project's main question is whether a **2-step hierarchy** helps compared with predicting the disease
directly. The hierarchy predicts the diagnostic **category** (step 1) first and then the **disease** within
that category (step 2). The question is tested with three model families of increasing size and
decreasing amounts of task-specific training:

| Version | Approach | Training data used |
|---|---|---|
| v1 | TF-IDF + linear models | supervised, all training notes |
| v2 | Fine-tuned biomedical BERT | supervised, all training notes |
| v3 | Zero-shot instruction-tuned LLM | none (prompting only) |

v1 and v2 are each trained in a **flat** form (one 1,393-way classifier) and a **hierarchical** form, so
the effect of the hierarchy can be measured with the model family held fixed.

## 2. Data

**Source:** [Evaluate LLMs for Rare disease diagnosis](https://www.kaggle.com/datasets/joetheguide/evaluate-llms-for-rare-disease-diagnosis)
(Kaggle, by Joetheguide, CC BY 4.0), an extracted and cleaned version of anonymized clinical cases from
ZebraMap, a rare-disease case repository; credit for collecting the cases goes to the ZebraMap authors.
Two files: a training
file (50,594 notes) and a separate evaluation file (6,915 notes). Each note has the disease name and, where
available, synonyms and ICD-10, ICD-11, OMIM, GARD and UMLS codes.

**Splits:** 10% of the training file is held out as a validation split (45,550 train / 5,044 val notes,
seed 42). Validation is used for hyper-parameter tuning and model selection. The evaluation file is used
only for final scores. A fixed random **1,000-note subset** of the evaluation file is the common test set
for all three versions, because the LLM is too slow and costly to run on all 6,915 notes.

The full data review, with tables and plots, is in
[reports/review/data_review.md](../reports/review/data_review.md). Its main findings:

### 2.1 Long-tailed labels

- Cases per disease: min 1, median 11, mean 36, max 810.
- **656 diseases (47%) have fewer than 10 training cases**, and 158 have exactly one.
- The 10 most frequent diseases account for 10.6% of all training cases.
- 26 evaluation diseases (28 notes, 0.4%) never occur in training. No trained model can predict them, so
  they count as errors, and a `seen_only` score is also reported.

### 2.2 Step-1 categories

The dataset has no category label, so one was built from the ICD codes (`src/categories.py`):

- the **ICD-10 chapter** of the disease (e.g. Neoplasms, Infectious & parasitic, Nervous system);
- the congenital chapter (Q) is split into its **blocks** (e.g. Congenital: circulatory system), because it
  would otherwise be one very large, mixed category;
- diseases without an ICD-10 code fall back to their ICD-11 chapter (43 diseases) or a manual ICD-10
  mapping (19 diseases);
- groups with fewer than 5 diseases are merged into "Other".

The result is **26 categories**, from Neoplasms (134 diseases, 11.8k training cases) down to Congenital:
urinary system (8 diseases, 50 cases). The most characteristic words per category (by TF-IDF) differ
clearly between categories, e.g. *tumor, chemotherapy, biopsy* for Neoplasms and *fever, infection, pcr*
for Infectious. This suggests the categories can be told apart from the text.

### 2.3 Note length

Notes have a median of 278 words (p95: about 880). **39% of notes are longer than BERT's 512-token
limit**, so v2 uses head+tail truncation, keeping the first 128 tokens and the end of the note. About 3%
of notes are very short (under 40 words) and often carry no diagnostic signal at all (e.g. a sentence about
patient consent), which caps the achievable accuracy.

### 2.4 Label noise: the most important data finding

A leakage check compared every validation and evaluation note with its nearest training note:

- **2,332 evaluation notes (33.8%) have exactly the same text as a training note, but only 14 of them
  carry the same disease label.**
- The validation split (drawn from the training file) has almost no overlap.

This is not leakage that would inflate the scores. It is **label noise**: the same case text is attached
to different, often unrelated, diseases in the two files. A model that learned the training label is
scored wrong on these notes. All results are therefore also reported on a **`clean` view** that drops
these notes.

## 3. Method

### 3.1 Hierarchy logic (shared by v1 and v2)

`src/hierarchy.py` combines the two steps the same way for both supervised models:

- **Soft routing (`hier`):** score(disease) = P(category of the disease | note) x P(disease | note, its
  category). Every disease keeps a score, so a step-1 mistake can be recovered if the right category has
  a reasonable probability.
- **Hard routing (`hier-hard`):** only diseases in the single most likely category are ranked; the rest
  get almost zero. This is the classic "pipeline" hierarchy: if step 1 is wrong, step 2 cannot be right.
- **Flat control:** one classifier over all 1,393 diseases. For comparison, its category prediction is
  the category with the highest summed disease probability.

### 3.2 v1: TF-IDF + linear models (`src/v1_classic.py`)

- Features: word 1-2-gram TF-IDF, 100,000 features, sublinear TF, English stop words removed.
- Step 1: multinomial logistic regression over the 26 categories (C tuned on validation; best C = 64).
- Step 2: one SGD logistic-regression model per category, over that category's diseases (class-balanced;
  alpha tuned on validation).
- Flat control: one SGD logistic-regression model over all diseases (alpha tuned on validation).
- Training and tuning take about 25 minutes on CPU in Docker.

### 3.3 v2: fine-tuned BiomedBERT (`src/v2_bert.py`)

- Encoder: `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext`, pre-trained on PubMed, the
  text close to the clinical style of the case descriptions.
- Input: 512 tokens with head+tail truncation.
- **hier:** the shared [CLS] vector feeds two heads. A category head (cross-entropy over categories) and a
  disease head trained with cross-entropy over the diseases of the *gold* category only, so it learns
  P(disease | category). Inference uses the soft/hard routing from 3.1.
- **flat:** a single disease head over all 1,393 diseases.
- Training: 4 epochs, batch size 16, AdamW (encoder learning rate 3e-5, heads 1e-3, weight decay 0.01),
  linear schedule with 6% warm-up, fp16, on a Google Colab T4 GPU.

Validation scores after each epoch (Top-1 / Top-5):

| Epoch | hier | flat |
|---|---|---|
| 1 | 0.483 / 0.686 | 0.494 / 0.703 |
| 2 | 0.532 / 0.737 | 0.553 / 0.751 |
| 3 | 0.560 / 0.755 | 0.573 / 0.772 |
| 4 | 0.571 / 0.758 | 0.583 / 0.775 |

Both were still improving slightly at epoch 4, but the gains were levelling off.

### 3.4 v3: zero-shot LLM (`src/v3_llm.py`, `src/llm_prompts.py`)

- Model: `Qwen/Qwen2.5-7B-Instruct`, loaded in 4-bit on a Colab T4 GPU, with greedy decoding.
- The same 2-step structure is done through prompting:
  1. the note plus the list of 26 categories, asking for one category as JSON;
  2. the note plus the diseases of the chosen category, asking for the 5 most likely as JSON.
- Notes are cut to 900 words (head + tail).
- Answers are mapped to dataset labels by exact match, then normalised match, then synonym, then fuzzy
  match. Answers that cannot be mapped count as wrong; this happened for 1.9% of notes.
- The LLM sees no training examples. Because it only ranks diseases inside the category it picked, v3
  behaves like **hard routing**.

## 4. Evaluation protocol

`src/evaluate.py` scores every system the same way, from a common predictions format:

- **Step 1:** category accuracy, category macro-F1 and a confusion matrix.
- **End-to-end:** disease Top-1 and Top-5 accuracy, macro-F1 (every disease weighted equally, so it
  rewards the rare ones), and weighted-F1.
- **Error decomposition:** each Top-1 error is classed as *wrong category* (step 1) or *right category,
  wrong disease* (step 2).
- **Long tail:** Top-1 accuracy by how many training cases the true disease has.
- **Views:** `full` (6,915 notes), `subset` (the fixed 1,000), `seen_only`, and `clean` (label-noise
  notes removed).

## 5. Results

The complete tables, plots and qualitative examples are in
[reports/comparison/comparison.md](../reports/comparison/comparison.md).

### 5.1 Full evaluation set (v1 vs v2, 6,915 notes)

| System | Category acc | Top-1 | Top-5 | Macro-F1 | Top-1 `clean` |
|---|---|---|---|---|---|
| v1-flat | 0.607 | 0.423 | 0.702 | 0.278 | 0.604 |
| v1-hier | 0.615 | 0.385 | 0.687 | 0.268 | 0.567 |
| v1-hier-hard | 0.615 | 0.371 | 0.531 | 0.258 | 0.547 |
| **v2-flat** | **0.686** | **0.471** | **0.738** | **0.348** | **0.652** |
| v2-hier | 0.673 | 0.460 | 0.721 | 0.325 | 0.631 |
| v2-hier-hard | 0.673 | 0.453 | 0.608 | 0.316 | 0.620 |

### 5.2 Common 1,000-note subset (v1 vs v2 vs v3)

| System | Category acc | Top-1 | Top-5 | Macro-F1 |
|---|---|---|---|---|
| v1-flat | 0.581 | 0.426 | 0.726 | 0.340 |
| v1-hier | 0.602 | 0.381 | 0.706 | 0.307 |
| v1-hier-hard | 0.602 | 0.372 | 0.534 | 0.293 |
| **v2-flat** | **0.679** | **0.489** | **0.765** | **0.428** |
| v2-hier | 0.657 | 0.457 | 0.760 | 0.393 |
| v2-hier-hard | 0.657 | 0.447 | 0.606 | 0.380 |
| v3-llm | 0.368 | 0.223 | 0.290 | 0.199 |

![subset metrics](../reports/comparison/subset_metrics.png)

### 5.3 Where the errors come from (subset)

| System | Correct | Wrong category | Right category, wrong disease |
|---|---|---|---|
| v1-flat | 0.426 | 0.370 | 0.204 |
| v1-hier | 0.381 | 0.406 | 0.213 |
| v2-flat | 0.489 | 0.325 | 0.186 |
| v2-hier | 0.457 | 0.338 | 0.205 |
| v3-llm | 0.223 | 0.591 | 0.186 |

![error decomposition](../reports/comparison/error_decomposition.png)

### 5.4 Long tail (subset, Top-1 by training frequency of the true disease)

| System | tail (<10 cases, n=53) | mid (10-100, n=421) | head (>100, n=523) |
|---|---|---|---|
| v1-flat | 0.075 | 0.385 | 0.497 |
| v1-hier | 0.132 | 0.306 | 0.468 |
| v2-flat | 0.264 | 0.439 | 0.554 |
| v2-hier | 0.264 | 0.401 | 0.524 |
| v3-llm | 0.151 | 0.192 | 0.256 |

![long tail](../reports/comparison/long_tail_accuracy.png)

## 6. Discussion

**Fine-tuned BERT is the best model.** v2 beats v1 on every metric: Top-1 +4.8 points on the full set,
macro-F1 +7. The macro-F1 gain shows the improvement is not only on common diseases. On the rarest
diseases v2 more than triples v1-flat's accuracy (0.264 vs 0.075).

**The hierarchy does not beat the flat model.** In both v1 and v2 the flat control has the best Top-1,
and the gap shrinks with the stronger model (v1: 4 points, v2: 1-3 points). The reason shows in the error
decomposition: a third or more of all notes get the wrong category, and those errors carry through to the
disease prediction. A flat model makes the same category confusions, but they cost it less because it
never commits to a category first. Hard routing makes this worse, mainly for Top-5 (v2: 0.721 to 0.608),
because a wrong category rules out the correct disease entirely. Soft routing recovers most of that loss.

**The hierarchy does help in one place:** in v1 it improves accuracy on rare diseases (0.132 vs 0.075).
A per-category model has fewer classes to separate, which helps the tail when features are weak. With
BERT the advantage disappears (0.264 for both).

**The zero-shot LLM fails mainly at step 1.** Qwen puts 59% of notes in the wrong category. When step 1
is right, it picks the right disease about 61% of the time (0.223 / 0.368), not far from v2-hier's 70%
(0.457 / 0.657). So the model has useful medical knowledge, but it does not know the dataset's category
convention. The categories follow ICD-10 chapter and block assignments that are not obvious from a case
description. A genetic syndrome, for example, can plausibly sit under "Congenital", "Endocrine &
metabolic" or "Nervous system", and only the trained models learn where this dataset puts it. The LLM's
accuracy also depends much less on how common a disease is, since it learned nothing from the training
counts. As a result it beats v1-flat on the rarest diseases (0.151 vs 0.075).

**Label noise sets a ceiling.** About a third of the evaluation notes repeat a training note's text with
a different disease, so every model is scored wrong on many of them. On the `clean` view, Top-1 rises by
about 18 points for every model (v2-flat: 0.471 to 0.652). The ranking of the models does not change.

## 7. Limitations

- **Single run per model.** No repeated seeds or confidence intervals, so differences of about 1 point
  (e.g. v2-flat vs v2-hier) should not be over-read. On the 1,000-note subset, one point is 10 notes.
- **v3 is not directly comparable.** It has no calibrated probabilities, it only ranks inside its chosen
  category, and it may have seen these case descriptions, or the publications they are based on, during pre-training (possible
  contamination).
- **Categories are derived, not given.** They come from ICD codes, plus manual mappings for 19 diseases.
  A different grouping could change the step-1 difficulty a lot.
- **Label noise** affects both training and evaluation. Only exact text duplicates were detected and
  handled; noisier labels that do not show up as duplicates remain.
- **Truncation.** 39% of notes are longer than BERT's 512 tokens, so v2 does not see the middle of
  those notes.

## 8. Next steps

- **Better step-1 prompting for v3:** list a few example diseases under each category in the step-1 prompt
  (one-shot or few-shot), so the LLM learns the dataset's category convention. This is the most direct fix
  for v3's main weakness.
- **Let v3 recover from step-1 errors:** e.g. ask for the top-2 or top-3 categories and pool their diseases
  in step 2, the prompting equivalent of soft routing.
- **Larger or medical LLMs**, through a GPU or a hosted API. `src/v3_llm.py` already supports an OpenRouter
  backend for hosted models.
- **Longer context for v2:** a long-document encoder (e.g. a Longformer-style model), or pooling over
  chunks of long notes.
- **Clean the training labels:** remove or relabel training notes that are duplicated with conflicting
  labels, then retrain.
- **Repeated runs** with different seeds, to give confidence intervals for the close comparisons.

## 9. Reproducing

See the README for the full pipeline. In short: everything except GPU training runs in Docker on CPU;
v2 training and v3 run in the Colab notebooks under `notebooks/`. Evaluation is shared code, and
`python -m src.compare` rebuilds every table and plot in this report from `reports/*/predictions.csv`.
