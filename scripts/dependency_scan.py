"""Dependency security scan (to-do 44, F9): checks every installed Python package (pip-audit) and every web package
(npm audit) against the public lists of known security problems. Only package names and versions are sent.

    .venv/bin/python scripts/dependency_scan.py          # exit 1 when a problem is found that is not accepted below

A problem with no fixed version yet can be accepted here, with the reason, so the scan stays useful: anything new
still fails it. Remove an entry once a fix is released and installed."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ACCEPTED = {
    # diskcache pickles what it caches: someone who can already write to its cache folder could run code. It is only
    # installed with the RAGAS extra, which runs as its own process for evaluations; no fixed version exists yet.
    "PYSEC-2026-2447": "diskcache (RAGAS only): needs write access to its cache folder; no fix released (2026-12-14)",
}


def python_problems() -> list[dict[str, str]]:
    out = subprocess.run([sys.executable, "-m", "pip_audit", "--progress-spinner", "off", "-f", "json"],
                         capture_output=True, text=True, cwd=ROOT, check=False)
    if not out.stdout.strip():
        raise SystemExit(f"pip-audit did not run (pip install -e '.[dev]'): {out.stderr.strip()[:300]}")
    found = {}
    for dep in json.loads(out.stdout)["dependencies"]:
        for v in dep.get("vulns", []):
            found[(dep["name"], v["id"])] = {"package": f"{dep['name']} {dep['version']}", "id": v["id"],
                                             "fix": ", ".join(v.get("fix_versions", [])) or "none yet"}
    return list(found.values())


def web_problems() -> list[dict[str, str]]:
    out = subprocess.run(["npm", "audit", "--json"], capture_output=True, text=True, cwd=ROOT / "web", check=False)
    report = json.loads(out.stdout or "{}")
    problems = []
    for name, v in report.get("vulnerabilities", {}).items():
        fix = v.get("fixAvailable")
        problems.append({"package": f"{name} {v.get('range', '')}".strip(), "id": v.get("severity", "?"),
                         "fix": f"{fix['name']}@{fix['version']}" if isinstance(fix, dict) else str(bool(fix)).lower()})
    return problems


def main() -> int:
    py, web = python_problems(), web_problems()
    new = [p for p in py if p["id"] not in ACCEPTED] + web
    print(f"Python packages: {len(py)} known problem(s), {len(py) - len([p for p in py if p['id'] not in ACCEPTED])} "
          f"accepted · web packages: {len(web)}")
    for p in py:
        if p["id"] in ACCEPTED:
            print(f"  accepted  {p['package']} {p['id']}: {ACCEPTED[p['id']]}")
    for p in new:
        print(f"  PROBLEM   {p['package']} {p['id']} (fixed in: {p['fix']})")
    print("no new problems" if not new else f"{len(new)} problem(s) to fix: upgrade the package, or accept it above "
          "with the reason")
    return 1 if new else 0


if __name__ == "__main__":
    raise SystemExit(main())
