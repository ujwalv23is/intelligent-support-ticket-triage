import re
from difflib import SequenceMatcher


def normalize(description):
    words = re.findall(r"\w+", description.casefold())
    return " ".join(sorted(words)) or description.strip()


def find_duplicate(description, tickets, threshold=0.80):
    """Return the closest active ticket and its similarity, or None."""
    query = normalize(description)
    best = None
    for ticket in tickets:
        if ticket["Label"] not in ("Open", "In Progress"):
            continue
        existing = normalize(ticket["Description"])
        score = SequenceMatcher(None, query, existing).ratio()
        if score >= threshold and (best is None or score > best[1]):
            best = (ticket, score)
    return best
