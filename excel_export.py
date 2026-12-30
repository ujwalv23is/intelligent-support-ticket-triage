import re
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.table import Table


def export_excel(tickets, destination):
    book = Workbook()
    sheet = book.active
    sheet.title = "Tickets"
    sheet.freeze_panes = "A2"
    sheet.sheet_view.showGridLines = False
    dates = ["Created At", "Updated At", "Resolved At"]
    feedback = ["Predicted Category", "Was Corrected", "Prediction Source"]
    sheet.append(["Ticket ID", "Description", "Final Category", "Priority", "Status", *dates, *feedback])
    for ticket in tickets:
        # Older exports used Category and had no feedback or timestamp fields.
        category = ticket["Final Category"] if "Final Category" in ticket else ticket["Category"]
        # Excel stores local dates without a time zone. All times here are IST.
        times = [datetime.fromisoformat(ticket[key]).replace(tzinfo=None)
                 if ticket.get(key) else None for key in dates]
        # Excel cannot store these control characters. Preserve the original in CSV.
        description = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", ticket["Description"])
        sheet.append([int(ticket["Ticket ID"]), description,
                      category, ticket["Priority"], ticket["Label"], *times,
                      *[ticket.get(key, "") for key in feedback]])
        # Keep customer text literal even when it starts with "=".
        sheet.cell(sheet.max_row, 2).data_type = "s"

    if tickets:
        sheet.add_table(Table(displayName="SupportTickets", ref=sheet.dimensions))

    colors = {"High": ("FFE1E1", "A31D32"), "Medium": ("FFF0C2", "865000"),
              "Low": ("D7F5E6", "116449")}
    edge = Side(style="thin", color="D7E2EA")
    border = Border(left=edge, right=edge, top=edge, bottom=edge)
    for row in sheet.rows:
        number = row[0].row
        for cell in row:
            background = "EFF6FA" if number % 2 else "FFFFFF"
            foreground = "20364A"
            if number == 1:
                background, foreground = "15435B", "FFFFFF"
            elif cell.column == 4 and cell.value in colors:
                background, foreground = colors[cell.value]
            cell.fill = PatternFill("solid", fgColor=background)
            cell.font = Font(name="Calibri", size=11, bold=number == 1 or cell.column == 4,
                             color=foreground)
            cell.border = border
            if 6 <= cell.column <= 8 and number > 1:
                cell.number_format = 'yyyy-mm-dd hh:mm:ss "IST"'
            cell.alignment = Alignment(vertical="center", wrap_text=cell.column == 2)

    sheet.row_dimensions[1].height = 26
    for column in sheet.columns:
        longest = max(len(str(cell.value)) for cell in column)
        width = min(75, max(16, longest + 5))
        sheet.column_dimensions[column[0].column_letter].width = 30 if 6 <= column[0].column <= 8 else width

    # Replace the previous workbook only after the new one is complete.
    with NamedTemporaryFile(dir=destination.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        book.save(temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
