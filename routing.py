"""Suggest a department using the locally tuned pipeline."""
import logging
from functools import lru_cache
from pathlib import Path


MODEL = Path(__file__).parent / "tuned_model" / "routing_candidate.joblib"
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
    import joblib

    model = joblib.load(path)
    if set(model.classes_) != set(DEPARTMENTS):
        raise ValueError("Unexpected routing labels")
    return model


def suggest_department(description, keyword_rule):
    try:
        model = load_model(MODEL, MODEL.stat().st_mtime_ns)
        # An empty feature vector would give an intercept-only prediction.
        if model[0].transform([description]).nnz:
            return str(model.predict([description])[0]), "Linear SVM"
        reason = "No recognized terms"
    except Exception:
        logging.exception("Could not run the local routing model")
        reason = "Model unavailable"
    return RULE_DEPARTMENTS[keyword_rule(description)], f"{reason} · keyword fallback"
