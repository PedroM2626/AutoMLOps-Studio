import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app.py"

def test_app_initialization():
    """Verify that app.py compiles and renders the main screen/sidebar without exceptions."""
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.run()
    
    # Assert no exceptions happened during execution
    assert not at.exception
    
    # Verify key structural elements are present on the rendered page
    assert len(at.sidebar) > 0


def test_starting_a_job_does_not_load_the_interface():
    """multiprocessing imports app.py again in every job, under the name __mp_main__."""
    code = (f"import runpy, sys; runpy.run_path({str(APP)!r}, run_name='__mp_main__'); "
            "sys.exit('streamlit' in sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)
