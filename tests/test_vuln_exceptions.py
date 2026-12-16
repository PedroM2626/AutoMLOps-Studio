"""The audit gate's exception list, checked without reaching PyPI.

`.github/vuln-exceptions.json` is what lets the CI audit tolerate advisories that cannot be fixed
here (pillow's, because AutoGluon caps `pillow<13`). It is only trustworthy while every row still
names the pin that is in the lock and the cap that forces it, so both are checked.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from audit_exceptions import (  # noqa: E402
    NeedsReport,
    Stale,
    flags_for,
    is_tolerated,
    load_entries,
    pinned_versions,
)

LOCKS = ("requirements.txt", "requirements-lite.txt", "demo/requirements.txt")


def _write_lock(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_every_lock_named_by_a_row_exists():
    for entry in load_entries():
        for lock in entry["locks"]:
            assert Path(lock).is_file(), f"{entry['package']} names a missing lock: {lock}"


def test_the_demo_lock_is_not_taken_for_the_main_one():
    """Both files are called requirements.txt; the rows for pillow 12 and h2o are not the demo's."""
    flags = flags_for("demo/requirements.txt", records=[])
    assert flags == []
    assert "--ignore-vuln=CVE-2024-7768" in flags_for("requirements.txt", records=[])


def test_rows_have_a_reason_and_a_revisit_condition():
    for entry in load_entries():
        assert len(entry["reason"]) > 40, entry["package"]
        assert len(entry["revisit"]) > 10, entry["package"]


def test_no_advisory_id_is_excused_by_two_rows():
    ids = [vuln_id for entry in load_entries() for vuln_id in (entry.get("ids") or [])]
    assert len(ids) == len(set(ids)), sorted(set(i for i in ids if ids.count(i) > 1))


def test_the_rows_describe_the_pins_the_locks_actually_carry():
    """Positive control for the staleness check below: if this is wrong, the gate is not running."""
    for lock in LOCKS:
        pins = pinned_versions(lock)
        for entry in load_entries():
            if lock not in entry["locks"]:
                continue
            normalized = entry["package"].lower().replace("_", "-")
            assert pins[normalized] == entry["version"], (lock, normalized, pins[normalized])


def test_a_moved_pin_refuses_to_inherit_its_predecessors_exception(tmp_path):
    """The rot this prevents: pillow goes to 13.0.0 and the eight ignored ids quietly start
    covering whatever is wrong with the new version."""
    text = Path("requirements.txt").read_text(encoding="utf-8").replace("pillow==12.3.0", "pillow==13.0.0")
    lock = _write_lock(tmp_path, "requirements.txt", text)
    with pytest.raises(Stale, match="pillow is pinned 13.0.0"):
        flags_for(lock)


def test_dropping_a_package_refuses_the_row_to_stay(tmp_path):
    text = "\n".join(line for line in Path("requirements.txt").read_text(encoding="utf-8").splitlines()
                     if not line.startswith("pillow=="))
    lock = _write_lock(tmp_path, "requirements.txt", text)
    with pytest.raises(Stale, match="no longer lists"):
        flags_for(lock)


def _report(tmp_path, advisories):
    """A pip-audit JSON report with one advisory per (package, version, id, fix) tuple."""
    dependencies = {}
    for package, version, vuln_id, fix in advisories:
        dependencies.setdefault((package, version), []).append(
            {"id": vuln_id, "aliases": ["GHSA-" + vuln_id[-4:] + "-x"], "fix_versions": [fix] if fix else []})
    body = {"dependencies": [{"name": name, "version": ver, "vulns": vulns}
                             for (name, ver), vulns in dependencies.items()]}
    path = tmp_path / "report.json"
    path.write_text(json.dumps(body), encoding="utf-8")
    return str(path)


def test_a_cap_row_tolerates_only_what_the_blocked_release_fixes(tmp_path):
    """The rule that replaced a hand-listed 16 ids: excused because 13.0.0 is out of reach, so an
    advisory fixed anywhere else is real exposure and must stay red."""
    entries = load_entries()
    fixed_by_cap = {"package": "pillow", "version": "12.3.0", "id": "CVE-2026-999999",
                    "aliases": [], "fix_versions": ["13.0.0"]}
    fixed_elsewhere = {"package": "pillow", "version": "12.3.0", "id": "CVE-2026-888888",
                       "aliases": [], "fix_versions": ["12.4.0"]}
    unfixed = {"package": "pillow", "version": "12.3.0", "id": "CVE-2026-777777",
               "aliases": [], "fix_versions": []}
    assert is_tolerated(fixed_by_cap, entries, "requirements.txt") is True
    assert is_tolerated(fixed_elsewhere, entries, "requirements.txt") is False
    assert is_tolerated(unfixed, entries, "requirements.txt") is False
    assert is_tolerated({"package": "aiohttp", "version": "3.14.4", "id": "CVE-2026-123456",
                         "aliases": [], "fix_versions": ["3.14.5"]}, entries, "requirements.txt") is False


def test_flags_from_a_report_cover_the_cap_advisories_and_only_those(tmp_path):
    report = _report(tmp_path, [
        ("pillow", "12.3.0", "CVE-2026-112895", "13.0.0"),
        ("pillow", "12.3.0", "CVE-2026-112402", "13.0.0"),
        ("pillow", "12.3.0", "CVE-2026-111111", "12.4.0"),
    ])
    flags = flags_for("requirements.txt", records=__import__("audit_exceptions").read_report(report))
    assert "--ignore-vuln=CVE-2026-112895" in flags
    assert "--ignore-vuln=CVE-2026-112402" in flags
    assert not any("111111" in flag for flag in flags)
    assert len(flags) == 7  # two advisories, id plus alias each, and the 3 ids of the h2o row


def test_a_cap_row_without_the_report_refuses_to_guess(tmp_path):
    with pytest.raises(NeedsReport, match="has to be checked against the audit report"):
        flags_for("requirements.txt")


def test_a_cap_row_can_name_several_unreachable_releases():
    """Dropping pkg_resources blocked setuptools 83.0.0 and every release after it, so an advisory
    fixed at 84.1.0 is as unreachable as one fixed at 83.0.0."""
    entries = load_entries()
    record_84 = {"package": "setuptools", "version": "81.0.0", "id": "GHSA-xmj3-9gf7-h52w",
                 "aliases": [], "fix_versions": ["84.1.0"]}
    record_83 = {"package": "setuptools", "version": "81.0.0", "id": "PYSEC-2026-3447",
                 "aliases": [], "fix_versions": ["83.0.0"]}
    assert is_tolerated(record_84, entries, "requirements.txt") is True
    assert is_tolerated(record_83, entries, "requirements.txt") is True


def test_a_reachable_alternative_keeps_the_advisory_red():
    """If one branch of the fix is a release the cap does not block, upgrading could help, so the
    exception must not swallow it."""
    entries = load_entries()
    record = {"package": "setuptools", "version": "81.0.0", "id": "CVE-2026-999999",
              "aliases": [], "fix_versions": ["83.0.0", "82.7.0"]}
    assert is_tolerated(record, entries, "requirements.txt") is False


def test_the_exceptions_file_is_machine_readable():
    data = json.loads(Path(".github/vuln-exceptions.json").read_text(encoding="utf-8"))
    assert isinstance(data["exceptions"], list) and data["exceptions"]
    assert isinstance(data["_comment"], list)


def test_the_caps_behind_the_rows_still_exist():
    """When one of these fails the cap is gone: raise the pin and delete the row."""
    from importlib.metadata import PackageNotFoundError, requires

    from packaging.requirements import Requirement

    try:
        needs = [Requirement(line) for line in requires("autogluon.multimodal")]
    except PackageNotFoundError:
        pytest.skip("AutoGluon is not installed")
    pillow = next(need for need in needs if need.name.lower() == "pillow")
    assert "13.0.0" not in pillow.specifier

    import featuretools
    assert "pkg_resources" in Path(featuretools.__file__).read_text(encoding="utf-8")


def test_locks_match_what_pyproject_asks_for():
    """The locks come from pyproject.toml; a requirement edited there without recompiling is caught."""
    import tomllib

    from packaging.requirements import Requirement
    from update_locks import LOCKS as COMPILED

    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    for lock, extras in COMPILED.items():
        pins = {name.lower().replace("_", "-").replace(".", "-"): version for name, version in pinned_versions(lock).items()}
        wanted = list(project["dependencies"])
        for extra in extras:
            wanted += project["optional-dependencies"][extra]
        for line in wanted:
            need = Requirement(line)
            if need.name == project["name"]:
                continue
            name = need.name.lower().replace("_", "-").replace(".", "-")
            assert need.specifier.contains(pins[name], prereleases=True), f"{lock}: {line} against {pins[name]}"
