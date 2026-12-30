import csv
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

from duplicates import find_duplicate
from routing import DEPARTMENTS, suggest_department


TICKET_FILE = Path(__file__).with_name("tickets.csv")
OLD_HEADERS = ["Ticket ID", "Description", "Category", "Priority", "Label"]
DATE_FIELDS = ["Created At", "Updated At", "Resolved At"]
FEEDBACK_FIELDS = ["Predicted Category", "Was Corrected", "Prediction Source"]
HEADERS = ["Ticket ID", "Description", "Final Category", "Priority", "Label",
           *DATE_FIELDS, *FEEDBACK_FIELDS]
IST = timezone(timedelta(hours=5, minutes=30))
STATUSES = ["Open", "In Progress", "Resolved", "Closed"]


def timestamp():
    return datetime.now(IST).isoformat(sep=" ", timespec="seconds")


def classify_ticket(description):
    words = set(re.findall(r"\w+", description.lower()))

    if words & {"payment", "refund", "invoice", "billing"}:
        return "Billing"
    if words & {"password", "login", "account"}:
        return "Account"
    if words & {"crash", "crashes", "crashing", "error", "bug"}:
        return "Technical"
    return "General"


def assign_priority(description):
    text = description.lower().replace("’", "'")
    text = " ".join(text.split())
    text = re.sub(r"\bnot urgent\b", "", text)
    words = set(re.findall(r"\w+", text))

    blocked_phrases = ("locked out", "can't log in", "cannot log in", "unable to work",
                       "can't sign in", "cannot sign in", "service is down")
    if words & {"urgent", "emergency", "outage"}:
        return "High"
    if any(re.search(rf"\b{phrase}\b", text) for phrase in blocked_phrases):
        return "High"
    if words & {"suggestion", "suggest", "minor", "typo"} or re.search(r"\bfeature request\b", text):
        return "Low"
    return "Medium"


def load_tickets(path=None):
    path = path or TICKET_FILE
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        legacy = reader.fieldnames in (OLD_HEADERS, OLD_HEADERS + DATE_FIELDS)
        if not legacy and reader.fieldnames not in (None, HEADERS):
            raise ValueError("Unexpected column names in tickets.csv")
        tickets = []
        ids = set()
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Wrong number of columns on CSV line {reader.line_num}.")
            ticket_id = row["Ticket ID"]
            if not ticket_id.isdecimal() or ticket_id in ids:
                raise ValueError(f"Invalid or duplicate ticket ID on CSV line {reader.line_num}.")
            ids.add(ticket_id)
            if row["Label"] not in STATUSES:
                raise ValueError(f"Unknown ticket status on CSV line {reader.line_num}.")
            if legacy:
                row["Final Category"] = row.pop("Category")
                for field in DATE_FIELDS + FEEDBACK_FIELDS:
                    row.setdefault(field, "")
            tickets.append(row)
        return tickets


def refresh_excel(path=None):
    from excel_export import export_excel

    path = path or TICKET_FILE
    export_excel(load_tickets(path), path.with_suffix(".xlsx"))


def save_ticket(description, category, priority, *, suggestion="", source="", path=None):
    if not description.strip():
        raise ValueError("Enter a ticket description.")
    tickets = load_tickets(path)
    next_id = max((int(ticket["Ticket ID"]) for ticket in tickets), default=0) + 1
    corrected = ""
    if suggestion:
        corrected = "Yes" if suggestion != category else "No"
    tickets.append({
        "Ticket ID": next_id, "Description": description, "Final Category": category,
        "Predicted Category": suggestion, "Was Corrected": corrected,
        "Prediction Source": source,
        "Priority": priority, "Label": "Open", "Created At": timestamp(),
        "Updated At": "", "Resolved At": "",
    })
    return write_tickets(tickets, path)


def update_status(ticket_id, status, *, path=None):
    if status not in STATUSES:
        raise ValueError("Choose a valid status.")
    tickets = load_tickets(path)
    matches = [row for row in tickets if row["Ticket ID"] == str(ticket_id)]
    if len(matches) != 1:
        raise ValueError("Expected exactly one ticket with this ID.")
    ticket = matches[0]
    if ticket["Label"] == status:
        return
    ticket["Label"] = status
    ticket["Updated At"] = timestamp()
    if status == "Resolved":
        ticket["Resolved At"] = ticket["Updated At"]
    elif status in ("Open", "In Progress"):
        ticket["Resolved At"] = ""
    return write_tickets(tickets, path)


def write_tickets(tickets, path=None):
    # Finish writing the replacement before touching the original CSV.
    path = path or TICKET_FILE
    temp = NamedTemporaryFile(mode="w", dir=path.parent, newline="",
                              encoding="utf-8", delete=False)
    temporary = Path(temp.name)
    try:
        with temp:
            writer = csv.DictWriter(temp, fieldnames=HEADERS)
            writer.writeheader()
            writer.writerows(tickets)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return sync_excel(path)


def sync_excel(path=None):
    try:
        refresh_excel(path)
    except ValueError as error:
        return f"Ticket saved in CSV. Check the data before refreshing Excel. {error}"
    except OSError as error:
        return f"Ticket saved in CSV. Excel update failed. Close tickets.xlsx and retry the export. {error}"


def show_tickets():
    rows = [HEADERS]
    for ticket in load_tickets():
        rows.append([ticket[column] for column in HEADERS])

    # Make each column wide enough for its longest value.
    widths = [max(map(len, column)) for column in zip(*rows)]
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    print(border)
    for row in rows:
        cells = [value.ljust(width) for value, width in zip(row, widths)]
        print("| " + " | ".join(cells) + " |")
        print(border)


if __name__ == "__main__":
    description = input("What problem are you having? ").strip()
    if not description:
        raise SystemExit("Please enter a description.")
    match = find_duplicate(description, load_tickets())
    if match:
        ticket, score = match
        print(f"Possible duplicate: #{ticket['Ticket ID']} ({ticket['Label']}, {score:.0%} similar)")
        print(ticket["Description"])
        if input("Save a separate ticket? [y/N] ").strip().lower() not in ("y", "yes"):
            raise SystemExit("No new ticket saved.")
    suggestion, source = suggest_department(description, classify_ticket)
    category = suggestion
    priority = assign_priority(description)
    print(f"Suggested department: {category} ({source}), priority: {priority}")
    for number, department in enumerate(DEPARTMENTS, 1):
        print(f"{number}. {department}")
    while True:
        choice = input("Enter to accept, department number to change, or q to cancel: ").strip()
        if not choice:
            break
        if choice.lower() == "q":
            raise SystemExit("No new ticket saved.")
        if choice in map(str, range(1, len(DEPARTMENTS) + 1)):
            category = DEPARTMENTS[int(choice) - 1]
            break
        print("Choose a number from 1 to 10.")
    warning = save_ticket(description, category, priority, suggestion=suggestion, source=source)
    print(warning or "Ticket saved.")
    show_tickets()
