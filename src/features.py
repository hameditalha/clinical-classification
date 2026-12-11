"""TF-IDF feature extractor for v1 (own module so saved models unpickle from any entry point)."""
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer


class Features:
    """Word 1-2gram TF-IDF (+ optional char 3-5gram TF-IDF)."""

    def __init__(self, word_max=100_000, char=False, char_max=50_000):
        self.word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.5, max_features=word_max,
                                    sublinear_tf=True, stop_words="english", strip_accents="unicode")
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=char_max,
                                    sublinear_tf=True) if char else None

    def fit_transform(self, texts):
        X = self.word.fit_transform(texts)
        return hstack([X, self.char.fit_transform(texts)]).tocsr() if self.char else X

    def transform(self, texts):
        X = self.word.transform(texts)
        return hstack([X, self.char.transform(texts)]).tocsr() if self.char else X

