"""Step-1 labels: map every disease to one diagnostic category derived from its ICD code.

Category = ICD-10 chapter, except the large congenital chapter (Q) which is split into its
ICD-10 blocks. Diseases without ICD-10 fall back to their ICD-11 chapter. Categories with
fewer than MIN_DISEASES_PER_CATEGORY diseases (in train) are merged into "Other".

Run:  python -m src.categories      (prints the category table; needs src.data to have run)
"""
import re

import pandas as pd

from src import config

OTHER = "Other"

# (letter, from, to, category) -- inclusive 2-digit ranges
ICD10_RANGES = [
    ("A", 0, 99, "Infectious & parasitic"), ("B", 0, 99, "Infectious & parasitic"),
    ("C", 0, 99, "Neoplasms"), ("D", 0, 48, "Neoplasms"),
    ("D", 50, 89, "Blood & immune disorders"),
    ("E", 0, 90, "Endocrine, nutritional & metabolic"),
    ("F", 0, 99, "Mental & behavioural"),
    ("G", 0, 99, "Nervous system"),
    ("H", 0, 59, "Eye & adnexa"), ("H", 60, 95, "Ear & mastoid"),
    ("I", 0, 99, "Circulatory system"),
    ("J", 0, 99, "Respiratory system"),
    ("K", 0, 93, "Digestive system"),
    ("L", 0, 99, "Skin & subcutaneous tissue"),
    ("M", 0, 99, "Musculoskeletal & connective tissue"),
    ("N", 0, 99, "Genitourinary system"),
    ("O", 0, 99, "Pregnancy & childbirth"),
    ("P", 0, 96, "Perinatal conditions"),
    ("Q", 0, 7, "Congenital: nervous system"),
    ("Q", 10, 18, "Congenital: eye, ear, face & neck"),
    ("Q", 20, 28, "Congenital: circulatory system"),
    ("Q", 30, 34, "Congenital: respiratory system"),
    ("Q", 35, 37, "Congenital: cleft lip & palate"),
    ("Q", 38, 45, "Congenital: digestive system"),
    ("Q", 50, 56, "Congenital: genital organs"),
    ("Q", 60, 64, "Congenital: urinary system"),
    ("Q", 65, 79, "Congenital: musculoskeletal system"),
    ("Q", 80, 85, "Congenital: skin & phakomatoses"),
    ("Q", 86, 89, "Congenital: multi-system syndromes"),
    ("Q", 90, 99, "Congenital: chromosomal abnormalities"),
    ("R", 0, 99, "Symptoms & abnormal findings"),
    ("S", 0, 99, "Injury & poisoning"), ("T", 0, 98, "Injury & poisoning"),
]

# ICD-11 chapter (first character of the code) -> the same category names
ICD11_CHAPTERS = {
    "1": "Infectious & parasitic", "2": "Neoplasms", "3": "Blood & immune disorders",
    "4": "Blood & immune disorders", "5": "Endocrine, nutritional & metabolic",
    "6": "Mental & behavioural", "8": "Nervous system", "9": "Eye & adnexa",
    "A": "Ear & mastoid", "B": "Circulatory system", "C": "Respiratory system",
    "D": "Digestive system", "E": "Skin & subcutaneous tissue",
    "F": "Musculoskeletal & connective tissue", "G": "Genitourinary system",
    "J": "Pregnancy & childbirth", "K": "Perinatal conditions",
    "L": "Congenital: multi-system syndromes", "M": "Symptoms & abnormal findings",
    "N": "Injury & poisoning",
}

# Diseases that have NO ICD-10 and NO ICD-11 code in the dataset: the ICD-10 code of their
# standard parent entry, assigned manually (documented in the data review).
MANUAL_ICD10 = {
    "Neuroendocrine neoplasm": "C75", "Non-Hodgkin lymphoma": "C85", "Myelodysplastic syndrome": "D46",
    "Malignant sex cord stromal tumor of ovary": "C56", "Carcinoma of esophagus": "C15",
    "Carcinoma of gallbladder and extrahepatic biliary tract": "C23", "Ependymal tumor": "C71",
    "Perineurioma": "D36", "Viral hemorrhagic fever": "A99", "Scleroderma": "M34",
    "Hemophilia": "D66", "Sideroblastic anemia": "D64", "Rare cutaneous lupus erythematosus": "L93",
    "Familial primary hyperparathyroidism": "E21", "Congenital isolated hyperinsulinism": "E16",
    "Duplication of the esophagus": "Q39", "Pulmonary valve agenesis": "Q22", "Brachyolmia": "Q77",
    "Frontonasal dysplasia": "Q75",
}

_ICD10_RE = re.compile(r"([A-Z])(\d{2})")


def icd10_category(code_field) -> str | None:
    """Category from the FIRST ICD-10 code in a field like 'E84.0; E84.1'."""
    if not isinstance(code_field, str):
        return None
    m = _ICD10_RE.search(code_field.upper())
    if not m:
        return None
    letter, num = m.group(1), int(m.group(2))
    for l, lo, hi, cat in ICD10_RANGES:
        if l == letter and lo <= num <= hi:
            return cat
    return None


def icd11_category(code_field) -> str | None:
    if not isinstance(code_field, str) or not code_field.strip():
        return None
    return ICD11_CHAPTERS.get(code_field.strip()[0].upper())


def raw_category(icd10, icd11, disease=None) -> str:
    return (icd10_category(icd10) or icd11_category(icd11)
            or icd10_category(MANUAL_ICD10.get(disease)) or OTHER)


def assign_categories(diseases: pd.DataFrame) -> pd.Series:
    """diseases: one row per disease with columns icd10, icd11, n_train.

    Returns the final category per disease. Merging of small categories is decided using
    diseases that occur in train only, so the hierarchy is identical for every model.
    """
    raw = diseases.apply(lambda r: raw_category(r["icd10"], r["icd11"], r["disease"]), axis=1)
    in_train = diseases["n_train"] > 0
    sizes = raw[in_train].value_counts()
    keep = set(sizes[sizes >= config.MIN_DISEASES_PER_CATEGORY].index) - {OTHER}
    return raw.where(raw.isin(keep), OTHER)


def main():
    d = pd.read_csv(config.DISEASES_CSV)
    tr = d[d.n_train > 0]
    table = (tr.groupby("category")
               .agg(diseases=("disease", "size"), train_cases=("n_train", "sum"))
               .sort_values("diseases", ascending=False))
    print(table.to_string())
    print(f"\n{len(table)} categories, {len(tr)} train diseases, "
          f"unassigned: {d.category.isna().sum()}")


if __name__ == "__main__":
    main()
