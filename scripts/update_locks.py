"""Regenerate requirements.txt, requirements-lite.txt and demo/requirements.txt from pyproject.toml.

    python scripts/update_locks.py                        # after editing pyproject.toml
    python scripts/update_locks.py --upgrade streamlit    # move one package (repeatable)
    python scripts/update_locks.py --fix-audit            # move what pip-audit can fix

Versions already in a lock are kept unless pyproject.toml or an option above moves them, so a
diff only shows what changed on purpose. The locks are universal (one file for Windows, Linux
and macOS) and need uv (`pip install uv`); --fix-audit also needs pip-audit.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_exceptions import is_tolerated, load_entries, read_report  # noqa: E402

PYTHON_VERSION = "3.13"
HEADER = "# Frozen lock, compiled from pyproject.toml. To update it, see docs/DOCUMENTATION.md, section 3.1.\n"
LOCKS = {
    "requirements.txt": ["vision", "nlp", "rl", "engines", "dev"],
    "requirements-lite.txt": ["vision", "nlp", "rl", "flaml"],
    # Streamlit Cloud has little memory and disk: no PyTorch, so no CUDA packages either.
    "demo/requirements.txt": ["flaml"],
}


def compile_lock(name: str, upgrades: list[str]) -> bool:
    """Rewrite one lock; True when its content changed."""
    target = ROOT / name
    before = target.read_text(encoding="utf-8") if target.exists() else ""
    command = [sys.executable, "-m", "uv", "pip", "compile", "pyproject.toml", "--universal",
               "--python-version", PYTHON_VERSION, "--no-annotate", "--no-header", "--quiet",
               "--no-emit-package", "pip"]
    for extra in LOCKS[name]:
        command += ["--extra", extra]
    for package in upgrades:
        command += ["--upgrade-package", package]
    with tempfile.TemporaryDirectory() as folder:
        # uv reads the versions to keep from the output file it is about to replace.
        output = Path(folder) / Path(name).name
        output.write_text(before, encoding="utf-8")
        subprocess.run([*command, "--output-file", str(output)], cwd=ROOT, check=True)
        lines = [line for line in output.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.startswith("#")]
    after = HEADER + "\n".join(lines) + "\n"
    target.write_text(after, encoding="utf-8", newline="\n")
    return after != before


def audit(name: str) -> list[dict]:
    """Advisories for a lock, as records; pip-audit exits with 1 when it finds any."""
    with tempfile.TemporaryDirectory() as folder:
        report = Path(folder) / "report.json"
        subprocess.run([sys.executable, "-m", "pip_audit", "-r", str(ROOT / name), "--no-deps", "--disable-pip",
                        "--progress-spinner", "off", "-f", "json", "-o", str(report)], cwd=ROOT, check=False)
        if not report.exists():
            raise SystemExit(f"pip-audit produced no report for {name}")
        return read_report(report)


def fixable(name: str, entries: list[dict]) -> list[str]:
    """Packages with a published fix that no exception row already explains."""
    return sorted({record["package"] for record in audit(name)
                   if record["fix_versions"] and not is_tolerated(record, entries, name)})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upgrade", action="append", default=[], metavar="PACKAGE", help="let this package move")
    parser.add_argument("--fix-audit", action="store_true", help="upgrade packages with a fixed advisory")
    arguments = parser.parse_args()
    entries, summary = load_entries(), {}
    for name in LOCKS:
        upgrades = arguments.upgrade + (fixable(name, entries) if arguments.fix_audit else [])
        if arguments.fix_audit and not upgrades:
            summary[name] = {"upgraded": [], "changed": False, "still_exposed": []}
            continue
        changed = compile_lock(name, upgrades)
        summary[name] = {"upgraded": upgrades, "changed": changed,
                         "still_exposed": fixable(name, entries) if arguments.fix_audit else []}
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
