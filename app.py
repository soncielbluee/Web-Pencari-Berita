"""Aplikasi Streamlit: Modern Information Retrieval - Semantic Search (Tugas 3 TKI).

Jalankan:  streamlit run app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import streamlit as st  # noqa: E402

import ui  # noqa: E402
from views import arena, bedah, beranda, evaluasi, pencarian, peta  # noqa: E402

st.set_page_config(page_title="Kabar Cari · Semantic Search", page_icon="📰", layout="wide")
ui.inject_theme()

page = st.navigation([
    st.Page(beranda.render, title="Beranda", url_path="beranda", default=True),
    st.Page(pencarian.render, title="Pencarian", url_path="pencarian"),
    st.Page(arena.render, title="Arena Perbandingan", url_path="arena"),
    st.Page(bedah.render, title="Bedah Query", url_path="bedah-query"),
    st.Page(peta.render, title="Peta Semantik", url_path="peta-semantik"),
    st.Page(evaluasi.render, title="Evaluasi", url_path="evaluasi"),
], position="top")
page.run()
