"""The guide (docs/GUIDE.md) is shown in the app and must describe what the app really has: every setting and every
web route is listed, and each route is explained. Add a setting or a route and this fails until the guide says so
(run `PYTHONPATH=src python scripts/guide_appendix.py` and paste its output over the appendices)."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from rag.api.settings import SPECS
from test_api import H, as_user

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "docs" / "GUIDE.md").read_text(encoding="utf-8")
ROUTE = re.compile(r'    @api\.(get|post|put|patch|delete)\("([^"]+)"')


def routes() -> list[str]:
    src = (ROOT / "src" / "rag" / "api" / "server.py").read_text(encoding="utf-8")
    return [f"{m.group(1).upper()} {m.group(2)}" for m in ROUTE.finditer(src)]


def test_every_setting_is_in_the_guide() -> None:
    missing = [s.key for s in SPECS if f"`{s.key}`" not in GUIDE]
    assert not missing, f"add these settings to Appendix A of docs/GUIDE.md: {missing}"


def test_every_route_is_in_the_guide() -> None:
    missing = [r for r in routes() if f"`{r}`" not in GUIDE]
    assert not missing, f"add these routes to Appendix B of docs/GUIDE.md: {missing}"


def test_every_route_is_explained() -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from guide_appendix import ROUTES  # type: ignore[import-not-found]

    unexplained = [r for r in routes() if not ROUTES.get(r)]
    assert not unexplained, f"scripts/guide_appendix.py has no explanation for: {unexplained}"


def test_the_appendices_match_what_the_script_makes() -> None:
    """Hand edits to the generated tables would be lost; they must come from the code."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import os

    from guide_appendix import routes_table, settings_table  # type: ignore[import-not-found]
    os.chdir(ROOT)
    assert settings_table() in GUIDE, "Appendix A is out of date: regenerate it with scripts/guide_appendix.py"
    assert routes_table() in GUIDE, "Appendix B is out of date: regenerate it with scripts/guide_appendix.py"


def test_the_guide_points_only_at_files_that_exist() -> None:
    for name in set(re.findall(r"`(docs/[A-Za-z0-9_.-]+\.md)`", GUIDE)):
        assert (ROOT / name).exists(), f"the guide mentions {name}, which does not exist"


def test_the_guide_page_gets_the_guide_and_only_when_signed_in(stack: Any) -> None:
    from fastapi.testclient import TestClient

    anonymous = TestClient(stack[0].app, headers=H)
    assert anonymous.get("/api/guide").status_code == 401
    r = as_user(stack, "alice").get("/api/guide")
    assert r.status_code == 200 and r.json()["markdown"] == GUIDE
    assert r.json()["markdown"].startswith("# Guide")


def test_the_route_table_says_who_may_call_each_route() -> None:
    """Read from the code a second way (the syntax tree, not the script's pattern): a route that needs sign-in was
    once listed as open to "anyone" because the pattern stopped at the ")" of a File(...) default."""
    import ast

    tree = ast.parse((ROOT / "src/rag/api/server.py").read_text(encoding="utf-8"))
    seen = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        for dec in node.decorator_list:
            if (isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.args
                    and isinstance(dec.func.value, ast.Name) and dec.func.value.id == "api"
                    and dec.func.attr in ("get", "post", "put", "patch", "delete")):
                needs = ast.dump(node.args)
                who = "admin" if "admin_only" in needs else ("signed in" if "current_user" in needs else "anyone")
                path = dec.args[0].value  # type: ignore[attr-defined]
                assert f"| `{dec.func.attr.upper()} {path}` | {who} |" in GUIDE, f"{dec.func.attr.upper()} {path}: {who}"
                seen += 1
    assert seen >= 80

