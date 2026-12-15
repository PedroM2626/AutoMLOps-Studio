from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app.py"

SECTIONS = [
    "🏠 Overview",
    "🗄️ Data",
    "⚙️ AutoML",
    "🤖 Reinforcement Learning",
    "🧪 Experiments",
    "📦 Registry & Deploy",
    "📉 Monitoring",
    "🔮 What-If Simulator",
]


@pytest.mark.parametrize("section", SECTIONS)
def test_every_section_renders_without_exceptions(section):
    """Each section module (src/ui/sections) must run on a fresh session."""
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["main_nav"] = section
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_router_covers_every_navigation_label():
    import re
    from pathlib import Path

    app_source = Path("app.py").read_text(encoding="utf-8")
    sidebar_source = Path("src/ui/sidebar.py").read_text(encoding="utf-8")
    for label in SECTIONS:
        assert f'"{label}"' in app_source, f"{label} is not routed in app.py"
        assert f'"{label}"' in sidebar_source, f"{label} is not offered in the sidebar"
    assert len(re.findall(r"\.render,", app_source)) == len(SECTIONS)
