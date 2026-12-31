"""Compare SVM settings without tuning on the final comparison fold."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "tuned_model"


def svm(C):
    return LinearSVC(C=C, dual=True, max_iter=5000, random_state=42)


def vectorizer(n):
    return TfidfVectorizer(ngram_range=(1, n), min_df=3, sublinear_tf=True)


def weights(y, partial):
    # A square root softens the full inverse-frequency weights from the original comparison.
    return np.sqrt(compute_sample_weight("balanced", y)) if partial else None


def fit_pipeline(X, y, settings):
    model = make_pipeline(vectorizer(int(settings["max_ngram"])), svm(settings["C"]))
    model.fit(X, y, linearsvc__sample_weight=weights(y, settings["partial_weight"]))
    return model


def export_for_app(model, descriptions):
    """Verify the portable representation before replacing the app's model."""
    import io
    import routing

    vectorizer, svm_model = model.steps[0][1], model.steps[1][1]
    buffer = io.BytesIO()
    np.savez_compressed(buffer, terms=vectorizer.get_feature_names_out().astype(str),
                        idf=vectorizer.idf_, coef=svm_model.coef_, bias=svm_model.intercept_,
                        classes=svm_model.classes_.astype(str))
    buffer.seek(0)
    portable = routing.read_weights(buffer)
    features = vectorizer.transform(descriptions)
    expected = svm_model.predict(features)
    for text, label, count in zip(descriptions, expected, features.getnnz(axis=1)):
        # The dashboard falls back to keyword rules for an empty feature vector.
        if routing.predict(text, portable) != (label if count else None):
            raise ValueError("Portable model predictions differ from the training pipeline.")
    routing.MODEL.write_bytes(buffer.getvalue())


def run():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT / "tobi_english_candidates.csv")
    X, y = data["Ticket Description"], data["Ticket Type"]
    previous = pd.read_csv(ROOT / "model_comparison" / "predictions.csv")
    assert y.equals(previous["Actual"]) and y.nunique() == 10
    split = StratifiedKFold(5, shuffle=True, random_state=42)
    for number, (_, indices) in enumerate(split.split(X, y), 1):
        assert previous.loc[indices, "Fold"].eq(number).all()
    train = previous.Fold <= 3
    valid = previous.Fold == 4
    test = previous.Fold == 5

    # Compare settings using only folds 1-4. Reuse each vocabulary across SVMs.
    trials = []
    for n in [1, 2]:
        tfidf = vectorizer(n)
        features = tfidf.fit_transform(X[train])
        validation = tfidf.transform(X[valid])
        for C in [0.5, 1.0, 2.0]:
            for partial in [False, True]:
                model = svm(C)
                model.fit(features, y[train], sample_weight=weights(y[train], partial))
                pred = model.predict(validation)
                trials.append(dict(max_ngram=n, C=C, partial_weight=partial,
                                   accuracy=accuracy_score(y[valid], pred),
                                   macro_f1=f1_score(y[valid], pred, average="macro")))
                print(trials[-1], flush=True)

    ranking = pd.DataFrame(trials).sort_values("macro_f1", ascending=False)
    ranking.to_csv(OUT / "validation.csv", index=False)
    best = ranking.iloc[0].to_dict()
    selected = fit_pipeline(X[~test], y[~test], best)
    results = previous.loc[test, ["Actual", "Linear SVM"]].rename(columns={"Linear SVM": "Original SVM"})
    results["Tuned SVM"] = selected.predict(X[test])
    results.to_csv(OUT / "predictions.csv", index_label="source_index")

    rows = []
    for name in ["Original SVM", "Tuned SVM"]:
        print(name, classification_report(y[test], results[name], digits=4))
        report = classification_report(y[test], results[name], output_dict=True)
        for label in sorted(y.unique()):
            rows.append({"model": name, "category": label, **report[label]})
    pd.DataFrame(rows).to_csv(OUT / "categories.csv", index=False)
    labels = sorted(y.unique())
    matrix = confusion_matrix(y[test], results["Tuned SVM"], labels=labels)
    pd.DataFrame(matrix, index=labels, columns=labels).to_csv(
        OUT / "confusion_matrix.csv", index_label="Actual (columns are predictions)")

    # The score above belongs to the held-out evaluation, not this full-data refit.
    final = fit_pipeline(X, y, best)
    path = OUT / "routing_candidate.joblib"
    joblib.dump(final, path, compress=3)
    restored = joblib.load(path)
    export_for_app(restored, X)
    assert len(restored.classes_) == 10
    assert (restored.predict(X.head(100)) == final.predict(X.head(100))).all()
    print("Saved and verified", best)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        run()
