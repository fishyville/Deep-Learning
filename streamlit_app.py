"""Entry point for Streamlit Community Cloud.

The app lives in "Final Project/", and Streamlit Cloud's installer cannot handle the space in that folder
name. So the cloud app starts from this file at the repository root, which uses the root requirements.txt
and .streamlit/config.toml, and simply runs Final Project/app.py.

Locally, keep using:  cd "Final Project"; streamlit run app.py
"""
import runpy
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent / "Final Project"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))          # so app.py can import the genre package

runpy.run_path(str(APP_DIR / "app.py"), run_name="__main__")
