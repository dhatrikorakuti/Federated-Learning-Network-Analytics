"""Root Streamlit entry point for Streamlit Community Cloud."""

from pathlib import Path
import runpy
import sys


PROJECT_DIR = Path(__file__).resolve().parent / "project"
if not PROJECT_DIR.is_dir():
    raise FileNotFoundError(f"Application source directory is missing: {PROJECT_DIR}")

sys.path.insert(0, str(PROJECT_DIR))
runpy.run_path(str(PROJECT_DIR / "app.py"), run_name="__main__")
