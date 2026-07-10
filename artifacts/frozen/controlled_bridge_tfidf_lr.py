from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline


def build_model(seed, threads):
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=20000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 4),
                    max_features=30000,
                    sublinear_tf=True,
                ),
            ),
        ],
        n_jobs=int(threads),
    )
    classifier = LogisticRegression(
        C=4.0,
        max_iter=2000,
        n_jobs=int(threads),
        random_state=int(seed),
        solver="lbfgs",
    )
    return Pipeline([("features", features), ("classifier", classifier)])
