import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer


class TextTfidfTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, max_features=5000, ngram_range=(1, 2), min_df=2):
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df

    def _flatten(self, values):
        array = np.asarray(values, dtype=object)
        if array.ndim > 1:
            array = array[:, 0]
        return [
            "" if value is None else str(value)
            for value in array
        ]

    def fit(self, X, y=None):
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features,
            ngram_range=tuple(self.ngram_range),
            min_df=self.min_df,
        )
        self.vectorizer_.fit(self._flatten(X))
        return self

    def transform(self, X):
        return self.vectorizer_.transform(self._flatten(X))

    def get_feature_names_out(self, input_features=None):
        prefix = (
            str(input_features[0]) if input_features is not None else "text"
        )
        return np.asarray(
            [
                f"{prefix}__{value}"
                for value in self.vectorizer_.get_feature_names_out()
            ],
            dtype=object,
        )
