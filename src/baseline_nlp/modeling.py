from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def build_vectorizer(tfidf_config: dict) -> TfidfVectorizer:
    ngram_range = tuple(tfidf_config["ngram_range"])
    return TfidfVectorizer(
        lowercase=True,
        ngram_range=ngram_range,
        max_features=tfidf_config["max_features"],
        min_df=tfidf_config["min_df"],
        sublinear_tf=tfidf_config["sublinear_tf"],
    )


def build_model_pipelines(config: dict, tfidf_config: dict) -> dict[str, Pipeline]:
    vectorizer = build_vectorizer(tfidf_config)

    return {
        "multinomial_nb": Pipeline(
            [
                ("tfidf", vectorizer),
                ("classifier", MultinomialNB(alpha=config["multinomial_nb"]["alpha"])),
            ]
        ),
        "logistic_regression": Pipeline(
            [
                ("tfidf", build_vectorizer(tfidf_config)),
                (
                    "classifier",
                    LogisticRegression(
                        C=config["logistic_regression"]["C"],
                        max_iter=config["logistic_regression"]["max_iter"],
                        random_state=42,
                    ),
                ),
            ]
        ),
    }
