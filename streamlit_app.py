#!/usr/bin/env python3
"""Top-level entry point for running the Streamlit Web Interface:
    streamlit run streamlit_app.py
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from code_indexer.streamlit_app import render_streamlit_app

if __name__ == "__main__":
    render_streamlit_app()
