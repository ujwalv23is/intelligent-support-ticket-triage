"""Separate held-out routing scores from live agent decisions."""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

PREDICTIONS = Path(__file__).parent / "tuned_model" / "predictions.csv"


def macro_f1(actual, predicted):
    # Per department, F1 = 2 * true positives / (actual count + predicted count).
    counts = actual.value_counts().add(predicted.value_counts(), fill_value=0)
    correct = actual[actual == predicted].value_counts().reindex(counts.index, fill_value=0)
    return (2 * correct / counts).mean()


def draw_matrix(actual, predicted):
    matrix = pd.crosstab(actual, predicted)
    labels = sorted(set(actual) | set(predicted))
    matrix = matrix.reindex(index=labels, columns=labels, fill_value=0)
    matrix.index.name = "Actual"
    matrix.columns.name = "Predicted"
    cells = matrix.stack().rename("Tickets").reset_index()
    cells["Share"] = cells["Tickets"] / cells.groupby("Actual")["Tickets"].transform("sum")
    short = {"Billing and Payments": "Billing", "Service Outages and Maintenance": "Outages",
             "Returns and Exchanges": "Returns", "Sales and Pre-Sales": "Sales",
             "Human Resources": "HR"}
    cells["From"] = cells["Actual"].replace(short)
    cells["To"] = cells["Predicted"].replace(short)
    order = [short.get(name, name) for name in labels]
    base = alt.Chart(cells).encode(
        x=alt.X("To:N", title="Predicted department", sort=order, axis=alt.Axis(labelAngle=-45)),
        y=alt.Y("From:N", title="Actual department", sort=order),
        tooltip=["Actual:N", "Predicted:N", "Tickets:Q",
                 alt.Tooltip("Share:Q", title="Share of row", format=".1%")])
    tiles = base.mark_rect(stroke="white").encode(
        color=alt.Color("Share:Q", scale=alt.Scale(domain=[0, 1], scheme="tealblues"),
                        legend=None))
    numbers = base.mark_text().encode(
        text="Tickets:Q", color=alt.condition(alt.datum.Share >= 0.55, alt.value("white"), alt.value("#102a43")))
    st.altair_chart((tiles + numbers).properties(height=355), width="stretch")


def show_evaluation():
    st.subheader("Historical model evaluation")
    try:
        data = pd.read_csv(PREDICTIONS, usecols=["Actual", "Original SVM", "Tuned SVM"])
    except (OSError, ValueError):
        st.warning("Evaluation unavailable. Check tuned_model/predictions.csv.")
        return
    if data.empty or data.isna().any().any():
        st.warning("The evaluation file is empty or incomplete.")
        return
    actual, predicted = data["Actual"], data["Tuned SVM"]
    st.caption("Tuned Linear SVM compared with the original SVM on the same held-out English tickets. Changes are in percentage points.")
    columns = st.columns(3)
    columns[0].metric("Test tickets", f"{len(data):,}", border=True)
    for column, label, score in [
        (columns[1], "Accuracy", lambda a, b: (a == b).mean()),
        (columns[2], "Macro F1", macro_f1),
    ]:
        current = score(actual, predicted)
        previous = score(actual, data["Original SVM"])
        column.metric(label, f"{current:.2%}", f"{100 * (current - previous):+.2f} pp", border=True)

    st.subheader("Confusion matrix")
    st.caption("Read across each row. The diagonal counts correct predictions. Darker cells represent a larger share of that row. Hover for details.")
    draw_matrix(actual, predicted)
    st.subheader("Most frequent routing errors")
    errors = data.loc[actual != predicted, ["Actual", "Tuned SVM"]].rename(columns={"Tuned SVM": "Predicted"})
    st.dataframe(errors.value_counts().head(10).reset_index(name="Tickets"),
                 hide_index=True, width="stretch")


def reviewed_tickets(tickets):
    return tickets[(tickets["Prediction Source"] == "Linear SVM") &
                   tickets["Was Corrected"].isin(["Yes", "No"])]


def show_corrections(changed):
    fields = ["Ticket ID", "Predicted Category", "Final Category", "Description"]
    st.dataframe(changed.iloc[::-1][fields], hide_index=True, width="stretch",
                 column_config={"Ticket ID": st.column_config.TextColumn(pinned=True)})


def show_feedback(tickets):
    st.subheader("Live agent feedback")
    st.caption("All saved ML reviews, independent of ticket search filters. These rates measure agent decisions. Keyword suggestions and missing feedback are excluded.")
    reviewed = reviewed_tickets(tickets)
    changed = reviewed[reviewed["Was Corrected"] == "Yes"]
    total = len(reviewed)
    count, accepted, corrected = st.columns(3)
    count.metric("Reviewed suggestions", total, border=True)
    accepted.metric("Acceptance rate", f"{(total - len(changed)) / total:.1%}" if total else "—", border=True)
    corrected.metric("Correction rate", f"{len(changed) / total:.1%}" if total else "—", border=True)
    if not total:
        st.info("Save a ticket after reviewing an ML suggestion to start tracking feedback.")
    elif changed.empty:
        st.caption("Agents accepted every reviewed suggestion.")
    else:
        st.write("**Corrected ML tickets**")
        show_corrections(changed)
        st.write("**Most frequently corrected suggestions**")
        pairs = changed.value_counts(["Predicted Category", "Final Category"])
        st.dataframe(pairs.reset_index(name="Corrections"), hide_index=True, width="stretch")
