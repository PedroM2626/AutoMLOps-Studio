"""The entry point and the packages of the online demo (demo/)."""
import re
import subprocess
import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo" / "streamlit_app.py"


def _pins(name):
    lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
    return dict(re.match(r"([\w.-]+)==([^ ;]+)", line).groups() for line in lines if "==" in line and line[0] != "#")


def test_the_demo_draws_the_app_on_every_rerun():
    at = AppTest.from_file(str(DEMO), default_timeout=90)
    for _ in range(2):  # the second run finds app.py already imported
        at.run()
        assert not at.exception
        assert len(at.sidebar) > 0


def test_a_job_of_the_demo_does_not_load_the_interface():
    code = (f"import runpy, sys; runpy.run_path({str(DEMO)!r}, run_name='__mp_main__'); "
            "sys.exit('streamlit' in sys.modules)")
    subprocess.run([sys.executable, "-c", code], check=True, timeout=60)


def test_the_demo_lock_is_small_and_matches_the_app():
    demo, full = _pins("demo/requirements.txt"), _pins("requirements-lite.txt")
    assert {"streamlit", "mlflow", "flaml", "openpyxl", "onnxruntime"} <= set(demo)
    heavy = {"torch", "torchvision", "transformers", "h2o", "lale", "ray", "stable-baselines3"}
    assert not heavy & set(demo) and not any(name.startswith("autogluon") for name in demo)
    assert {name: (version, full.get(name)) for name, version in demo.items() if full.get(name) != version} == {}
