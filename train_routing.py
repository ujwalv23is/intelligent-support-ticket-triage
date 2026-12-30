"""Compare ticket routing models on the English Tobi-Bueck data."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "model_comparison"


def compare():
    data = pd.read_csv(ROOT / "tobi_english_candidates.csv")
    X, y = data["Ticket Description"], data["Ticket Type"]
    keys = X.str.casefold().str.replace(r"\W+", " ", regex=True).str.strip()
    if not keys.is_unique or keys.isna().any() or y.isna().any():
        raise ValueError("Check duplicate descriptions and missing fields before training.")
    OUT.mkdir(exist_ok=True)
    models = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=500),
        "Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(random_state=42, max_iter=5000),
    }
    predictions = pd.DataFrame({"Actual": y})
    vectorizer = TfidfVectorizer(min_df=3, sublinear_tf=True)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train, test) in enumerate(splitter.split(X, y), 1):
        # Each fold learns its vocabulary and class frequencies from training rows only.
        train_X = vectorizer.fit_transform(X.iloc[train])
        test_X = vectorizer.transform(X.iloc[test])
        train_y = y.iloc[train]
        weights = compute_sample_weight("balanced", train_y)
        predictions.loc[test, "Fold"] = fold

        for name, estimator in models.items():
            for balanced in (False, True):
                if balanced and name == "Majority baseline":
                    continue
                label = name + (" (balanced)" if balanced else "")
                model = clone(estimator)
                model.fit(train_X, train_y, sample_weight=weights if balanced else None)
                predictions.loc[test, label] = model.predict(test_X)
        print(f"Fold {fold} complete: {len(test)} held-out tickets", flush=True)

    assert not predictions.isna().any().any()
    labels = sorted(y.unique())
    results, categories = [], []
    for name in predictions.columns[2:]:
        scores = classification_report(y, predictions[name], output_dict=True, zero_division=0)
        macro = scores["macro avg"]
        results.append({"Model": name, "Accuracy": scores["accuracy"],
                        "Macro precision": macro["precision"], "Macro recall": macro["recall"],
                        "Macro F1": macro["f1-score"]})
        for category in labels:
            categories.append({"Model": name, "Category": category, **scores[category]})

    summary = pd.DataFrame(results).sort_values("Macro F1", ascending=False)
    print(summary.to_string(index=False), flush=True)
    summary.to_csv(OUT / "comparison.csv", index=False)
    pd.DataFrame(categories).to_csv(OUT / "categories.csv", index=False)
    predictions.to_csv(OUT / "predictions.csv", index=False)

    winner = summary.iloc[0]["Model"]
    matrix = confusion_matrix(y, predictions[winner], labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        OUT / "confusion_matrix.csv", index_label="Actual category (columns are predictions)")

    # Refit the selected model on all examples after scoring held-out predictions.
    estimator = clone(models[winner.removesuffix(" (balanced)")])
    pipeline = make_pipeline(vectorizer, estimator)
    weights = compute_sample_weight("balanced", y) if winner.endswith("(balanced)") else None
    pipeline.fit(X, y, **{pipeline.steps[-1][0] + "__sample_weight": weights})
    path = OUT / "routing_model.joblib"
    joblib.dump(pipeline, path, compress=3)
    restored = joblib.load(path)
    assert (restored.predict(X.head(50)) == pipeline.predict(X.head(50))).all()
    print("Saved and verified:", winner)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        compare()
