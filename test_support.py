"""Run with python -m unittest -v. All ticket writes use temporary files."""
import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

import routing
import triage
from duplicates import find_duplicate


class TicketTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.csv = Path(folder.name) / "tickets.csv"
        self.xlsx = self.csv.with_suffix(".xlsx")
        self.enterContext(patch.object(triage, "TICKET_FILE", self.csv))

    def test_priority(self):
        for text, expected in [
            ("not    urgent", "Medium"), ("Service is downloading", "Medium"),
            ("Service is DOWN!", "High"), ("not urgent, I cannot log in", "High"),
            ("Minor typo", "Low"), ("Urgent feature request", "High"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(triage.assign_priority(text), expected)

    def test_model_and_fallback(self):
        suggestion = routing.suggest_department("I need a copy of my invoice", triage.classify_ticket)
        self.assertEqual(suggestion, ("Billing and Payments", "Linear SVM"))
        with patch.object(routing, "MODEL", self.csv), self.assertLogs(level="ERROR"):
            label, source = routing.suggest_department("password", triage.classify_ticket)
        self.assertEqual(label, "Customer Service")
        self.assertIn("fallback", source)

    def test_duplicate_only_while_active(self):
        for status in triage.STATUSES:
            row = {"Description": "My payment failed!", "Label": status}
            match = find_duplicate("my payment faild", [row])
            self.assertEqual(bool(match), status in ("Open", "In Progress"))

    def test_old_csv_and_excel_refresh(self):
        for headers in (triage.OLD_HEADERS, triage.OLD_HEADERS + triage.DATE_FIELDS):
            with self.csv.open("w", newline="", encoding="utf8") as file:
                writer = csv.writer(file)
                writer.writerow(headers)
                writer.writerow(["5", "Invoice", "Billing", "Medium", "Open"] +
                                [""] * (len(headers) - 5))
            triage.refresh_excel()
            sheet = load_workbook(self.xlsx).active
            self.assertEqual(sheet["C1"].value, "Final Category")
            self.assertEqual(sheet["C2"].value, "Billing")
            self.assertIsNone(sheet["J2"].value)
            triage.save_ticket("Test", "IT Support", "Low")
            self.assertEqual(triage.load_tickets()[1]["Ticket ID"], "6")

    def test_status_and_feedback(self):
        triage.save_ticket("Network", "IT Support", "Medium",
                           suggestion="Technical Support", source="Linear SVM")
        triage.update_status(1, "Resolved")
        resolved = triage.load_tickets()[0]
        self.assertTrue(resolved["Resolved At"])
        triage.update_status(1, "Closed")
        self.assertEqual(triage.load_tickets()[0]["Resolved At"], resolved["Resolved At"])
        triage.update_status(1, "Open")
        reopened = triage.load_tickets()[0]
        self.assertEqual(reopened["Resolved At"], "")
        self.assertEqual(reopened["Created At"], resolved["Created At"])
        self.assertEqual(reopened["Was Corrected"], "Yes")

    def test_locked_excel_can_retry_without_duplicate(self):
        with patch("triage.refresh_excel", side_effect=PermissionError("locked")):
            warning = triage.save_ticket("Ticket", "General Inquiry", "Low")
        self.assertIn("saved in CSV", warning)
        triage.refresh_excel()
        self.assertEqual(load_workbook(self.xlsx).active.max_row, 2)

    def test_description_round_trip(self):
        text = '=1+1, "quoted"\nsecond line\x01'
        triage.save_ticket(text, "General Inquiry", "Low")
        self.assertEqual(triage.load_tickets()[0]["Description"], text)
        cell = load_workbook(self.xlsx).active["B2"]
        self.assertEqual(cell.data_type, "s")
        self.assertEqual(cell.value, text[:-1])

    def test_invalid_csv_preserved(self):
        self.csv.write_text(",".join(triage.HEADERS) + "\n1,missing fields\n")
        before = self.csv.read_bytes()
        with self.assertRaises(ValueError):
            triage.save_ticket("Test", "IT Support", "Low")
        self.assertEqual(self.csv.read_bytes(), before)
        app = self.dashboard()
        self.assertIn("Cannot read", app.error[0].value)

    def dashboard(self):
        app = AppTest.from_file(str(Path(__file__).with_name("dashboard.py")), default_timeout=40).run()
        self.assertFalse(app.exception)
        return app

    def test_demo_isolates_visitors(self):
        script = str(Path(__file__).with_name("demo.py"))
        first = AppTest.from_file(script, default_timeout=40).run()
        self.assertFalse(first.exception)
        first.text_area[0].input("I need a copy of my invoice")
        for label in ["Review ticket", "Save ticket"]:
            next(b for b in first.button if b.label == label).click().run()
            self.assertFalse(first.exception)
        self.assertEqual(first.metric[0].value, "1")
        self.assertTrue(first.get("download_button"))
        second = AppTest.from_file(script, default_timeout=40).run()
        self.assertFalse(second.exception)
        self.assertEqual(second.metric[0].value, "0")
        self.assertFalse(second.get("download_button"))
        self.assertFalse(self.csv.exists())

    def test_dashboard(self):
        app = self.dashboard()

        def click(label):
            next(button for button in app.button if button.label == label).click().run()
            self.assertFalse(app.exception)

        text = "I need a copy of my invoice"
        app.text_area[0].input(text)
        click("Review ticket")
        app.selectbox(key="chosen_department").select("IT Support").run()
        click("Save ticket")
        self.assertEqual(triage.load_tickets()[0]["Final Category"], "IT Support")
        self.assertEqual(app.metric[3].value, "100.0%")
        app.toggle[0].set_value(True).run()
        self.assertEqual(len(app.dataframe[0].value.columns), len(triage.HEADERS))
        app.text_area[0].input(text)
        click("Review ticket")
        self.assertTrue(app.warning)
        click("Cancel new ticket")
        self.assertEqual(len(triage.load_tickets()), 1)
        app.text_input[0].input("no matching text")
        click("Search")
        self.assertEqual(app.metric[0].value, "0")
        click("Reset")
        self.assertEqual(app.metric[0].value, "1")
        app.sidebar.selectbox[-1].select("In Progress").run()
        click("Save status")
        click("Refresh Excel file")
        self.assertEqual(load_workbook(self.xlsx).active["E2"].value, "In Progress")
        self.assertIn("69.08%", [metric.value for metric in app.metric])
