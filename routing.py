"""Suggest a department using the locally tuned pipeline."""
import logging
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np


MODEL = Path(__file__).parent / "tuned_model" / "routing.npz"
DEPARTMENTS = [
    "Billing and Payments", "Customer Service", "General Inquiry",
    "Human Resources", "IT Support", "Product Support", "Returns and Exchanges",
    "Sales and Pre-Sales", "Service Outages and Maintenance", "Technical Support",
]
RULE_DEPARTMENTS = {
    "Billing": "Billing and Payments", "Account": "Customer Service",
    "Technical": "Technical Support", "General": "General Inquiry",
}


@lru_cache(maxsize=1)
def load_model(path, modified_time):
    # The timestamp changes the cache key when the model is replaced.
    return read_weights(path)


def read_weights(path):
    with np.load(path, allow_pickle=False) as model:
        if model["classes"].tolist() != DEPARTMENTS:
            raise ValueError("Unexpected routing labels")
        vocabulary = {term: i for i, term in enumerate(model["terms"].tolist())}
        return vocabulary, model["idf"], model["coef"], model["bias"]


def predict(description, model):
    """Apply the trained word TF-IDF and SVM weights without a training runtime."""
    vocabulary, idf, coef, bias = model
    words = re.findall(r"\b\w\w+\b", description.lower())
    counts = Counter(words)
    counts.update(a + " " + b for a, b in zip(words, words[1:]))
    features = [(vocabulary[word], n) for word, n in counts.items() if word in vocabulary]
    if not features:
        return None
    indices, frequencies = zip(*features)
    indices = list(indices)
    values = (1 + np.log(frequencies)) * idf[indices]
    values /= np.linalg.norm(values)
    scores = coef[:, indices] @ values + bias
    return DEPARTMENTS[int(scores.argmax())]


def suggest_department(description, keyword_rule):
    try:
        model = load_model(MODEL, MODEL.stat().st_mtime_ns)
        suggestion = predict(description, model)
        if suggestion:
            return suggestion, "Linear SVM"
        reason = "No recognized terms"
    except Exception:
        logging.exception("Could not run the local routing model")
        reason = "Model unavailable"
    return RULE_DEPARTMENTS[keyword_rule(description)], f"{reason} · keyword fallback"
