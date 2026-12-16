"""Entry point of the online demo on Streamlit Cloud: the same app with fewer packages.

Streamlit Cloud installs the requirements.txt next to the file it runs, so pointing it here
gives the demo demo/requirements.txt (no PyTorch, AutoGluon, H2O or Lale) instead of the full
lock of the repository. Deploy it with Python 3.13.
"""
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parent.parent)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from app import main  # noqa: E402

# As in app.py: a training job imports this file again and must not draw the interface.
if __name__ == "__main__":
    main()
