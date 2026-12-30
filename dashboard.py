import pandas as pd
import streamlit as st
from duplicates import find_duplicate
from performance import reviewed_tickets, show_corrections, show_evaluation, show_feedback
from routing import DEPARTMENTS, suggest_department

from triage import (HEADERS, STATUSES, assign_priority, classify_ticket,
                    load_tickets, refresh_excel, save_ticket, update_status)


st.set_page_config(page_title="Support desk", page_icon=":material/support_agent:", layout="wide")
ticket_path = globals().get("demo_path")
if ticket_path is not None:
    st.info("Demo session · Use fictional tickets only. A new browser session starts with an empty queue.")
st.html("""
<style>
.stMainBlockContainer {padding-top: 3.8rem; max-width: 1500px}
[data-testid="stMetric"] {border-top: 3px solid #159e95; border-radius: 12px}
.st-key-summary [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {border-top-color:#5783df}
.st-key-summary [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {border-top-color:#e28b48}
.st-key-summary [data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] {border-top-color:#9985da}
</style>
""")
with st.container(horizontal=True, vertical_alignment="center"):
    st.title(":material/support_agent: Support desk")
    st.button("Refresh", icon=":material/refresh:")

with st.sidebar:
    st.subheader("Ticket actions")
    create, update = st.tabs(["New ticket", "Update status"])


def save_review():
    description, _, suggestion, source = st.session_state.pending_ticket
    category = st.session_state.chosen_department
    priority = assign_priority(description)
    try:
        warning = save_ticket(description, category, priority, suggestion=suggestion,
                              source=source, path=ticket_path)
    except (OSError, ValueError) as error:
        st.session_state.save_error = str(error)
        return
    del st.session_state.pending_ticket
    st.session_state.save_result = (warning, category, priority)


# Save callbacks run before the page renders, so one read covers both sidebar and list.
try:
    records = load_tickets(ticket_path)
except (OSError, ValueError) as error:
    st.error(f"Cannot read tickets.csv. {error} Check the file and refresh.")
    st.stop()

with create:
    if "save_error" in st.session_state:
        st.error(f"Could not save ticket. {st.session_state.pop('save_error')}")
    if "pending_ticket" not in st.session_state:
        with st.form("new_ticket", clear_on_submit=True):
            description = st.text_area("Describe the issue", max_chars=2000 if ticket_path else None).strip()
            submitted = st.form_submit_button("Review ticket", type="primary", width="stretch")

        if submitted and not description:
            st.warning("Enter a description first.")
        elif submitted:
            match = find_duplicate(description, records)
            suggestion, source = suggest_department(description, classify_ticket)
            st.session_state.pending_ticket = (description, match, suggestion, source)
            st.rerun()
    else:
        description, match, suggestion, source = st.session_state.pending_ticket
        st.caption("New request")
        st.text(description)
        if match:
            existing, score = match
            st.warning(f"Possible duplicate · {score:.0%} text similarity")
            st.caption(f"Ticket #{existing['Ticket ID']} · {existing['Label']}")
            st.text(existing["Description"])
        priority = assign_priority(description)
        st.write(f"Suggested department: **{suggestion}**")
        st.caption(f"{source} · {priority} priority")
        st.selectbox("Department to save", DEPARTMENTS, key="chosen_department",
                     index=DEPARTMENTS.index(suggestion))
        st.button("Save separate ticket" if match else "Save ticket", type="primary",
                  on_click=save_review)
        st.button("Cancel new ticket", on_click=st.session_state.pop, args=("pending_ticket",))

    if "save_result" in st.session_state:
        warning, category, priority = st.session_state.pop("save_result")
        if warning:
            st.warning(warning)
        else:
            st.success(f"Saved · {category} · {priority} priority")

tickets = pd.DataFrame(records, columns=HEADERS)
tickets = tickets.rename(columns={"Label": "Status"})

with update:
    if "status_message" in st.session_state:
        st.success(st.session_state.pop("status_message"))
    if "excel_warning" in st.session_state:
        st.warning(st.session_state.pop("excel_warning"))
    if tickets.empty:
        st.caption("Create a ticket to update its status.")
    else:
        by_id = tickets.set_index("Ticket ID")
        ticket_id = st.selectbox("Ticket ID", by_id.index.tolist())
        ticket = by_id.loc[ticket_id]
        current = ticket["Status"]
        st.text(ticket["Description"])
        st.badge(current, color="green" if current in ("Resolved", "Closed") else "blue")
        status = st.selectbox("New status", STATUSES, index=STATUSES.index(current),
                              key=f"status_{ticket_id}_{current}")
        if st.button("Save status", disabled=status == current):
            try:
                warning = update_status(ticket_id, status, path=ticket_path)
            except (OSError, ValueError) as error:
                st.error(f"Could not save status. {error}")
            else:
                st.session_state.status_message = f"Ticket #{ticket_id} updated to {status}."
                if warning:
                    st.session_state.excel_warning = warning
                st.rerun()

with st.sidebar:
    st.divider()
    if ticket_path is not None:
        workbook = ticket_path.with_suffix(".xlsx")
        if workbook.exists():
            st.download_button("Download Excel", workbook.read_bytes(), "demo-tickets.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    else:
        st.caption("Excel updates automatically. Retry here after closing a locked workbook.")
    if ticket_path is None and st.button("Refresh Excel file", icon=":material/table_view:", width="stretch"):
        try:
            refresh_excel()
            st.success("Updated tickets.xlsx in the project folder.")
        except ValueError as error:
            st.warning(f"Check the ticket data before refreshing Excel. {error}")
        except OSError as error:
            st.warning(f"Close tickets.xlsx and try again. {error}")


def reset_search():
    st.session_state.search_mode = "Description"
    st.session_state.search_text = ""
    st.session_state.match_case = False
    for field in ("Final Category", "Priority", "Status"):
        st.session_state[f"filter_{field}"] = "All"


desk, performance = st.tabs(["Tickets", "Model Performance"])
with performance:
    with st.container(border=True):
        show_evaluation()
    with st.container(border=True):
        show_feedback(tickets)

with desk:
    stats = st.container(key="summary")
    with st.form("ticket_search"):
        with st.container(horizontal=True, vertical_alignment="center"):
            query = st.text_input("Search tickets", placeholder="Enter part of a description or an exact ticket ID",
                                  icon=":material/search:", label_visibility="collapsed", key="search_text").strip()
            st.form_submit_button("Search", type="primary")
            st.form_submit_button("Reset", on_click=reset_search)
        with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
            mode = st.radio("Search by", ["Description", "Ticket ID", "Both"],
                            horizontal=True, key="search_mode", label_visibility="collapsed")
            match_case = st.checkbox("Match case in descriptions", key="match_case")

    filtered = tickets
    if query and not tickets.empty:
        id_match = tickets["Ticket ID"] == query
        text_match = tickets["Description"].str.contains(
            query, case=match_case, regex=False, na=False
        )
        if mode == "Ticket ID":
            filtered = tickets[id_match]
        elif mode == "Description":
            filtered = tickets[text_match]
        else:
            filtered = tickets[id_match | text_match]

    for column, field in zip(st.columns(3), ["Final Category", "Priority", "Status"]):
        options = sorted(tickets[field].unique())
        choice = column.selectbox(field, ["All", *options], key=f"filter_{field}")
        if choice != "All":
            filtered = filtered[filtered[field] == choice]

    reviewed = reviewed_tickets(filtered)
    changes = reviewed[reviewed["Was Corrected"] == "Yes"]
    rate = f"{len(changes) / len(reviewed):.1%}" if len(reviewed) else "—"
    total, opened, high, feedback = stats.columns(4)
    total.metric("Tickets", len(filtered), border=True)
    opened.metric("Open", (filtered["Status"] == "Open").sum(), border=True)
    high.metric("High priority", (filtered["Priority"] == "High").sum(), border=True)
    feedback.metric("ML correction rate", rate, border=True,
                    help="Share of reviewed Linear SVM suggestions changed before saving. Excludes keyword and unknown suggestions.")
    if not changes.empty:
        recent = ", ".join(f"#{ticket_id}" for ticket_id in changes["Ticket ID"].tail(3)[::-1])
        feedback.caption(f"Corrected: {recent}" + (" …" if len(changes) > 3 else ""))
    if tickets.empty:
        st.info("Create your first ticket in the sidebar.")
    elif filtered.empty:
        st.info("No tickets match. Try another search or select Reset to see all tickets.")
    else:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.subheader(f"Ticket list · {len(filtered):,} of {len(tickets):,}")
            details = st.toggle("Show all columns")
        view = filtered.iloc[::-1].copy()
        config = {
            "Ticket ID": st.column_config.TextColumn("ID", pinned=True, width=65),
            "Description": st.column_config.TextColumn(width=350),
            "Final Category": st.column_config.TextColumn("Department", width=200),
        }
        if not details:
            view = view[["Ticket ID", "Description", "Priority", "Status", "Final Category"]]
            # Show each value as a colored tag only in the compact display.
            for field, options, colors in [
                ("Priority", ["High", "Medium", "Low"], ["red", "orange", "green"]),
                ("Status", STATUSES, ["blue", "orange", "green", "gray"]),
            ]:
                view[field] = view[field].map(lambda value: [value])
                config[field] = st.column_config.MultiselectColumn(
                    options=options, color=colors, width=130)
        else:
            st.caption("Dates use India Standard Time. Blank fields indicate unavailable information.")
        st.dataframe(view, hide_index=True, width="stretch", column_config=config, row_height=40)
        st.caption("Newest first by default. Use Update status in the sidebar to change a ticket.")

        categories, priorities = st.columns(2)
        with categories.container(border=True):
            st.subheader("Tickets by category")
            counts = filtered["Final Category"].value_counts()
            st.bar_chart(counts, horizontal=True, color="#159e95", height=max(220, 32 * len(counts)))
        with priorities.container(border=True):
            st.subheader("Tickets by priority")
            counts = filtered["Priority"].value_counts()
            counts = counts.reindex(["High", "Medium", "Low"], fill_value=0)
            st.bar_chart(counts, color="#5265CA", sort=False, height=220)

    with st.expander(f"Corrected ML tickets ({len(changes)})"):
        if reviewed.empty:
            st.caption("No reviewed ML suggestions in this selection.")
        else:
            st.caption(f"Agents changed {len(changes)} of {len(reviewed)} ML suggestions. Filters use the final category.")
            if not changes.empty:
                show_corrections(changes)
                st.caption("Corrections by department")
                pairs = changes.groupby(["Predicted Category", "Final Category"]).size()
                st.dataframe(pairs.sort_values(ascending=False).reset_index(name="Corrections"),
                             hide_index=True, width="stretch")
