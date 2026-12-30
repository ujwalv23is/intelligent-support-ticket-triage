"""Streamlit entry point for a demo with temporary, session-specific files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy

import streamlit as st


if "demo_folder" not in st.session_state:
    st.session_state.demo_folder = TemporaryDirectory(prefix="support-demo-")

dashboard = Path(__file__).with_name("dashboard.py")
runpy.run_path(str(dashboard), init_globals={
    "demo_path": Path(st.session_state.demo_folder.name) / "tickets.csv"
})
