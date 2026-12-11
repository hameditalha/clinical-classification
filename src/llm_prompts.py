"""v3 prompt templates and output parsing / label matching for the zero-shot LLM."""
import json
import re
import unicodedata

from rapidfuzz import fuzz, process

SYSTEM = ("You are an expert physician specialised in rare diseases. You read clinical case "
          "descriptions and give the most likely diagnosis. Answer only with the requested JSON.")

CATEGORY_PROMPT = """Clinical case:
\"\"\"{note}\"\"\"

Step 1. Which diagnostic category does the underlying disease of this patient belong to?
Choose exactly ONE category from this list (copy the name exactly):
{categories}

Answer with JSON only: {{"category": "<category name>"}}"""

DISEASE_PROMPT = """Clinical case:
\"\"\"{note}\"\"\"

Step 2. The underlying disease belongs to the category "{category}".
Candidate diseases in this category:
{diseases}

Return the 5 most likely diagnoses for this patient, chosen from the candidate list (copy names
exactly), most likely first. Answer with JSON only: {{"diagnoses": ["<d1>", "<d2>", "<d3>", "<d4>", "<d5>"]}}"""


def truncate_words(text, n):
    w = text.split()
    return text if len(w) <= n else " ".join(w[: n // 4] + ["[...]"] + w[-(n - n // 4):])


def category_messages(note, cats):
    listing = "\n".join(f"- {c}" for c in cats)
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": CATEGORY_PROMPT.format(note=note, categories=listing)}]


def disease_messages(note, category, diseases):
    listing = "\n".join(f"- {d}" for d in sorted(diseases))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": DISEASE_PROMPT.format(note=note, category=category, diseases=listing)}]


# ---------------------------------------------------------------- parsing
def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse_json(text, key):
    """Extract a JSON value from model output; falls back to quoted strings / lines."""
    for m in re.finditer(r"\{.*?\}", text, flags=re.S):
        try:
            v = json.loads(m.group(0)).get(key)
            if v:
                return v
        except (json.JSONDecodeError, AttributeError):
            continue
    quoted = re.findall(r'"([^"]{3,})"', text)
    quoted = [q for q in quoted if q not in (key, "category", "diagnoses")]
    if quoted:
        return quoted if key == "diagnoses" else quoted[0]
    lines = [l.strip(" -*0123456789.") for l in text.splitlines() if l.strip()]
    return lines if key == "diagnoses" else (lines[0] if lines else "")


class LabelMatcher:
    """Map free-text LLM answers to dataset labels: exact -> normalised -> synonym -> fuzzy."""

    def __init__(self, names, synonyms: dict | None = None, threshold=85):
        self.names = list(names)
        self.by_norm = {norm(n): n for n in self.names}
        known = set(self.names)
        for name, syn in (synonyms or {}).items():
            if isinstance(syn, str) and name in known:
                for s in syn.split(";"):
                    self.by_norm.setdefault(norm(s), name)
        self.keys = list(self.by_norm)
        self.threshold = threshold

    def match(self, answer, restrict=None):
        """Returns (label or None, how). restrict: optional set of allowed labels (preferred)."""
        if not isinstance(answer, str) or not answer.strip():
            return None, "empty"
        if answer in self.names and (restrict is None or answer in restrict):
            return answer, "exact"
        n = norm(answer)
        hit = self.by_norm.get(n)
        if hit and (restrict is None or hit in restrict):
            return hit, "normalised/synonym"
        keys = [k for k in self.keys if restrict is None or self.by_norm[k] in restrict]
        if keys:
            best = process.extractOne(n, keys, scorer=fuzz.token_sort_ratio)
            if best and best[1] >= self.threshold:
                return self.by_norm[best[0]], f"fuzzy({best[1]:.0f})"
        if restrict is not None:      # the model may name a disease from another category
            return self.match(answer, None)
        return None, "unmatched"
