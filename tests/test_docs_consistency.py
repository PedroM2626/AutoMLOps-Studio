"""Keep README.md / docs/DOCUMENTATION.md honest: facts they state are checked against the code."""
import json
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
DOCS = (ROOT / "docs" / "DOCUMENTATION.md").read_text(encoding="utf-8")
CHANGELOG = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")


def _requirements() -> dict[str, str]:
    pins = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        match = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", line)
        if match:
            pins[match.group(1).lower().replace("_", "-")] = match.group(2)
    return pins


def test_one_version_everywhere():
    from src import __version__

    package = json.loads((ROOT / "package.json").read_text(encoding="utf-8"))["version"]
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    badge = re.search(r"badge/Version-([\d.]+)-", README).group(1)
    latest_entry = re.search(r"^## \[([\d.]+)\]", CHANGELOG, re.M).group(1)
    assert {__version__, package, pyproject, badge, latest_entry} == {__version__}


def test_python_version_is_consistent():
    docker = re.search(r"^FROM python:([\d.]+)", (ROOT / "Dockerfile").read_text(), re.M).group(1)
    ci = re.search(r'python-version: "([\d.]+)"', (ROOT / ".github/workflows/ci.yml").read_text()).group(1)
    devcontainer = re.search(r"python:1-([\d.]+)-", (ROOT / ".devcontainer/devcontainer.json").read_text()).group(1)
    assert docker == ci == devcontainer
    assert f"Python {docker}" in README and f"Python {docker}" in DOCS


def test_documented_pins_match_requirements():
    pins = _requirements()
    section = DOCS.split("### 3.1 Requirements")[1].split("### 3.2")[0]
    rows = re.findall(r"^\| ([A-Za-z0-9_.\-]+) \| ([\d.]+) \|$", section, re.M)
    assert rows, "the pinned-version table disappeared from the docs"
    for package, version in rows:
        assert pins.get(package.lower().replace("_", "-")) == version, package


def test_requirements_has_no_yanked_pin_we_know_of():
    # transformers 4.57.0 was yanked from PyPI ("error in the setup causing installation issues").
    assert _requirements()["transformers"] != "4.57.0"


def test_every_test_file_is_listed_in_docs():
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        assert f"`{path.name}`" in DOCS, f"{path.name} missing from the Testing table"


def test_every_source_module_is_documented():
    for path in sorted((ROOT / "src").rglob("*.py")):
        if path.name == "__init__.py" or "__pycache__" in path.parts:
            continue
        assert path.name in DOCS, f"{path.relative_to(ROOT)} is not described in the module reference"


def test_every_workflow_is_documented():
    for path in sorted((ROOT / ".github" / "workflows").glob("*.yml")):
        assert path.name in DOCS and path.name in README, path.name


def test_node_version_matches_workflows():
    versions = set(re.findall(r'node-version: "(\d+)"', (ROOT / ".github/workflows/build-electron.yml").read_text()))
    assert len(versions) == 1
    assert f"Node.js {versions.pop()}" in DOCS


def test_api_routes_and_env_vars_are_documented():
    import api

    for route in api.app.routes:
        path = getattr(route, "path", "")
        if path and not path.startswith(("/docs", "/redoc", "/openapi")):
            assert f"`{path}`" in DOCS, f"{path} missing from the API reference"
    source = (ROOT / "api.py").read_text(encoding="utf-8")
    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    for name in set(re.findall(r'(?:os\.getenv|_int_env)\(\s*"([A-Z_]+)"', source)):
        assert name in DOCS, f"{name} missing from docs"
        assert name in env_example, f"{name} missing from .env.example"


def test_rl_environments_are_documented_and_exist_in_gymnasium():
    from src.engines import reinforcement_learning as rl

    for env_id in (*rl.BUILTIN_RL_ENVIRONMENTS, *rl.BOX2D_RL_ENVIRONMENTS):
        assert env_id in DOCS, env_id
    # Gymnasium 1.x only has the v3 LunarLander; the old ids must not be advertised.
    assert "LunarLander-v2" not in DOCS and "LunarLanderContinuous-v2" not in DOCS
    gymnasium = pytest.importorskip("gymnasium")
    for env_id in rl.BUILTIN_RL_ENVIRONMENTS:
        assert env_id in gymnasium.registry, f"{env_id} is not a registered Gymnasium environment"


def test_every_task_type_in_readme_is_in_docs():
    tasks = set(re.findall(r"^\| \*\*[\w ]+\*\* \| `(\w+)` \|", README, re.M))
    assert len(tasks) >= 20
    for task in tasks:
        assert f"`{task}`" in DOCS or task == "rl_agent", f"{task} missing from docs task table"


def test_vision_status_claims_match_the_engine():
    vision = (ROOT / "src/engines/vision.py").read_text(encoding="utf-8")
    if "NotImplementedError" not in vision:
        assert "NotImplementedError" not in README
        assert "NotImplementedError" not in DOCS


def test_navigation_sections_are_documented():
    from src.ui.sections import data, overview  # noqa: F401  (import check)

    app_source = (ROOT / "app.py").read_text(encoding="utf-8")
    for label in re.findall(r'^\s+"[^\w"]*\s?([A-Za-z&\- ]+)": \w+\.render,', app_source, re.M):
        assert label.strip() in README and label.strip() in DOCS, label


def test_relative_links_in_docs_resolve():
    for text, base in ((README, ROOT), (DOCS, ROOT / "docs")):
        for target in re.findall(r"\]\(((?!https?:|#|mailto:)[^)\s]+)\)", text):
            assert (base / target.split("#")[0]).exists(), f"broken link: {target}"
