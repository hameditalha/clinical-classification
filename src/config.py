"""Central configuration: paths, seeds and default hyper-parameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

TRAIN_CSV = DATA_RAW / "train_split_50k_cases.csv"
EVAL_CSV = DATA_RAW / "evaluation.csv"

# processed artefacts (written by src.data)
TRAIN_PQ = DATA_PROC / "train.parquet"
VAL_PQ = DATA_PROC / "val.parquet"
EVAL_PQ = DATA_PROC / "eval.parquet"
DISEASES_CSV = DATA_PROC / "diseases.csv"            # disease metadata incl. category + train counts
DISEASE_TO_CAT_CSV = DATA_PROC / "disease_to_category.csv"
EVAL_SUBSET_CSV = DATA_PROC / "eval_subset_1000.csv"

SEED = 42
VAL_FRAC = 0.10
EVAL_SUBSET_N = 1000
MIN_DISEASES_PER_CATEGORY = 5   # smaller ICD chapters/blocks are merged into "Other"

# frequency buckets (by number of training cases of the true disease)
BUCKETS = [("unseen", 0, 0), ("tail (<10)", 1, 9), ("mid (10-100)", 10, 100), ("head (>100)", 101, 10**9)]

# v2 defaults
BERT_MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"
BERT_MAX_LEN = 512
BERT_HEAD_TOKENS = 128          # head+tail truncation: keep first 128 tokens, rest from the end

# v3 defaults
LLM_MODEL = "Qwen/Qwen2.5-7B-Instruct"
LLM_MAX_NOTE_WORDS = 900
