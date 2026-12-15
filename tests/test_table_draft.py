"""Questions drafted for spreadsheets (to-do Tb4): the model writes the question and its SQL, the answer key is
computed by running that SQL read-only, a second query written from the question alone must get the same answer, and
drafts that cannot be checked are left out with their reason. Real tables (CSV and a two-sheet workbook) through the
real table engine; the model is scripted."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag import tables
from rag.eval import draft, table_draft
from rag.eval.draft import Options, Piece, build_units, draft_set
from rag.eval.table_draft import Table, TableDrafter, drafter_for, fmt, join_pairs, same_result, same_value

POLICY = ("# Refund policy\n\n## Large orders\n\nOrders over 300 EUR need a manager's approval before they ship. "
          "Customers in the gold tier get free shipping on every order. " * 3)


def make_tables(tmp: Path) -> list[Table]:
    from openpyxl import Workbook

    (tmp / "orders.csv").write_text("order_id,customer_id,amount,currency\n" + "\n".join(
        f"O{i},C{i % 4},{i * 50},{'EUR' if i % 2 else 'USD'}" for i in range(1, 13)) + "\n")
    (tmp / "customers.csv").write_text("customer_id,tier\nC0,gold\nC1,silver\nC2,gold\nC3,bronze\n")
    wb = Workbook()
    ws = wb.active
    ws.title = "Revenue"
    ws.append(["year", "revenue"])
    for y, r in ((2021, 100.5), (2022, 120.25)):
        ws.append([y, r])
    staff = wb.create_sheet("Staff")
    staff.append(["year", "employees"])
    staff.append([2022, 315])
    wb.save(tmp / "report.xlsx")
    found = []
    for name in ("orders.csv", "customers.csv", "report.xlsx"):
        path = tmp / name
        for sheet in [*tables.sheet_names(path)] or [None]:
            info = tables.describe(path, sheet=sheet, cache_dir=tmp / "cache")
            found.append((name, path, sheet, info))
    names = tables.table_names([tables.TableRef(p, s) for _, p, s, _ in found])
    return [Table(n, str(p), s, sql, tuple((c["name"], c["type"]) for c in i["columns"]), i["rows"],
                  tuple(tuple(r) for r in i["sample"]), tuple(i.get("data_notes") or ()))
            for (n, p, s, i), sql in zip(found, names, strict=True)]


def runner(tmp: Path) -> Any:
    def run(tabs: Any, sql: str) -> dict[str, Any]:
        return tables.query_many([tables.TableRef(Path(t.path), t.sheet, t.name) for t in tabs], sql, limit=20,
                                 cache_dir=tmp / "cache")
    return run


def by_name(tabs: list[Table], name: str) -> Table:
    return next(t for t in tabs if t.name == name)


class Writer:
    """Writes the given items for every table job. The second query (the check) writes each question's own query
    again, unless the question's number is in `wrong`: then a query with another answer, or for a "cannot answer"
    question a query that answers it. A question without a query is one the second call says it cannot answer."""

    def __init__(self, items: list[dict[str, Any]], wrong: frozenset[int] = frozenset()) -> None:
        self.items, self.wrong, self.prompts, self.seconds = items, wrong, [], []

    def __call__(self, system: str, prompt: str) -> str:
        self.prompts.append(prompt)
        if system.startswith("You answer test questions about spreadsheets with SQL"):
            self.seconds.append(prompt)
            assert "SELECT" not in prompt.split("Questions:")[1], "the second call never sees the first query"
            asked = [line.split(". ", 1)[1] for line in prompt.split("Questions:\n\n")[1].splitlines() if ". " in line]
            out = []
            for n, question in enumerate(asked, 1):
                it = next(i for i in self.items if i["question"] == question)
                if n in self.wrong:
                    out.append({"n": n, "sql": "SELECT 123456"})
                elif it.get("sql"):
                    out.append({"n": n, "sql": it["sql"]})
                else:
                    out.append({"n": n, "cannot": "missing"})
            return json.dumps(out)
        return json.dumps(self.items)


def test_the_answer_key_is_computed_by_running_the_query_not_written_by_the_model(tmp_path: Path) -> None:
    tabs = make_tables(tmp_path)
    write = Writer([{"question": "What is the total value of all orders in the order list?",
                     "sql": "SELECT SUM(amount) FROM orders", "expected": "999"}])  # a wrong "answer" is ignored
    d = TableDrafter([by_name(tabs, "orders")], runner(tmp_path))
    res = draft_set(write, [], Options(n=1, kinds=("facts",)), [], drafter=d, workers=1)
    [q] = res.drafted
    total = sum(i * 50 for i in range(1, 13))
    assert q["expected"] == f"{total:,}" and [f"{total:,}", str(total)] in q["must_include"]
    assert q["group"] == "drafted-table" and q["source"] == "orders.csv" and q["status"] == "pending"
    assert "SELECT SUM(amount) FROM orders" in q["notes"] and "computed by running" in q["notes"]
    assert "orders" in write.prompts[0] and "order_id" in write.prompts[0], "the model saw the table's columns"


def test_the_writer_and_the_second_query_see_the_data_notes_measured_over_every_row(tmp_path: Path) -> None:
    tabs = make_tables(tmp_path)
    orders = by_name(tabs, "orders")
    assert any("currencies cannot be added" in n for n in orders.notes)
    write = Writer([{"question": "What is the largest single order amount?", "sql": "SELECT MAX(amount) FROM orders"}])
    draft_set(write, [], Options(n=1, kinds=("facts",)), [], drafter=TableDrafter([orders], runner(tmp_path)),
              workers=1)
    assert all("Data notes (measured over every row):" in p for p in write.prompts)


def test_difficulty_is_described_for_tables_not_for_reading_text(tmp_path: Path) -> None:
    tabs = make_tables(tmp_path)
    d = TableDrafter([by_name(tabs, "orders")], runner(tmp_path))
    job = d.plan(Options(n=1, kinds=("facts",)))[0][0]
    hard = d._system(job, Options(complexity="hard"))
    assert "several conditions together" in hard and "careful reading" not in hard
    assert "one obvious group" in d._system(job, Options(complexity="easy"))


def test_queries_that_fail_change_data_find_nothing_or_list_too_much_are_left_out_with_their_reason(
        tmp_path: Path) -> None:
    tabs = make_tables(tmp_path)
    write = Writer([
        {"question": "How many orders were placed in euros?", "sql": "SELEC COUNT(*) FROM orders"},
        {"question": "Please remove every order from the list?", "sql": "DELETE FROM orders"},
        {"question": "Which orders are there in the order list?", "sql": "SELECT order_id FROM orders"},
        {"question": "How many orders were placed in yen?", "sql": "SELECT amount FROM orders WHERE currency='JPY'"},
        {"question": "How many orders were placed in euros?",
         "sql": "SELECT COUNT(*) FROM orders WHERE currency = 'EUR'"}])
    d = TableDrafter([by_name(tabs, "orders")], runner(tmp_path))
    res = draft_set(write, [], Options(n=5, kinds=("facts",), check=False), [], drafter=d, workers=1)
    assert [q["expected"] for q in res.drafted] == ["6"]
    assert res.dropped["the query did not run"] >= 2  # a typo, and a write the read-only engine refuses
    assert res.dropped["the answer has too many values to check"] >= 1
    assert res.dropped["the query found nothing"] >= 1
    assert len(tables.query(tmp_path / "orders.csv", "SELECT * FROM t", cache_dir=tmp_path / "cache")["rows"]) == 12


def test_a_question_is_kept_only_when_a_second_query_written_from_the_question_alone_gets_its_answer(
        tmp_path: Path) -> None:
    tabs = make_tables(tmp_path)
    write = Writer([{"question": "What is the largest single order amount?", "sql": "SELECT MAX(amount) FROM orders"},
                    {"question": "What is the smallest single order amount?", "sql": "SELECT MAX(amount) FROM orders"},
                    {"question": "What is the average order amount in euros?",
                     "sql": "SELECT AVG(amount) FROM orders WHERE currency = 'EUR'"}],
                   wrong=frozenset({2}))
    d = TableDrafter([by_name(tabs, "orders")], runner(tmp_path))
    res = draft_set(write, [], Options(n=3, kinds=("facts",)), [], drafter=d, workers=1)
    assert [q["question"] for q in res.drafted] == ["What is the largest single order amount?",
                                                    "What is the average order amount in euros?"]
    assert res.dropped["a second query, written separately, got a different answer (the question is unclear or a "
                       "query is wrong)"] >= 1
    assert write.seconds, "the check is a second call"


def test_a_second_query_that_finds_the_question_unanswerable_or_does_not_run_drops_it(tmp_path: Path) -> None:
    tabs = make_tables(tmp_path)
    d = TableDrafter([by_name(tabs, "orders")], runner(tmp_path))
    job = d.plan(Options(n=1, kinds=("facts",)))[0][0]
    it = {"question": "How many orders?", "_rows": [[12]]}
    assert d._agrees(job, it, {"n": 1, "cannot": "x"}) == "a second query found the tables cannot answer it"
    assert d._agrees(job, it, {"n": 1, "sql": "SELEC 1"}) == "the second query did not run"
    assert d._agrees(job, it, {"n": 1, "sql": "SELECT COUNT(*) AS orders FROM orders"}) == ""
    # csv-stress, 2026-12-14: "customers from Canada" was keyed on the orders' country. Two readings, two answers: the
    # check says so instead of writing one query that may or may not match the key
    both = {"n": 1, "sql": "SELECT COUNT(*) FROM orders", "unclear": "customer's country / order's country"}
    assert d._agrees(job, it, both) == draft.UNCLEAR
    assert "more than one way" in table_draft._SECOND and '"unclear"' in table_draft._SECOND


@pytest.mark.parametrize(("key", "other", "same"), [
    ([[705.55]], [[705.5523]], True),  # rounded by one query, not by the other
    ([[1251313902.2]], [[1252294815.78]], False),  # the "4,618.44" amounts dropped by one query
    ([["Beauty", 1251313902]], [["beauty", 1251313902.2, 108238]], True),  # case, rounding, an extra column
    ([["paypal", 705.55], ["card", 702.77]], [["paypal", 705.55], ["cod", 702.62]], False),  # another order
    ([["paypal", 705.55]], [["paypal", 705.55], ["card", 702.77]], True),  # the key's rows come first
    ([[14.54]], [[0.1454]], False),  # a share as a percentage and as a fraction is not the same answer
])
def test_two_results_are_the_same_answer_up_to_rounding_case_and_extra_columns(key: Any, other: Any,
                                                                                 same: bool) -> None:
    assert same_result(key, other) is same
    assert same_value("1,859", 1859)


def test_the_plan_covers_every_table_joins_tables_that_share_a_column_and_mixes_in_documents(tmp_path: Path) -> None:
    tabs = make_tables(tmp_path)
    assert {(a.name, b.name) for a, b in join_pairs(tabs)} >= {("orders", "customers")}
    units = build_units({"policy.md": [Piece(POLICY, None, None, "Large orders")]})
    d = TableDrafter(tabs, runner(tmp_path), units)
    jobs, _ = d.plan(Options(n=20, complexity="hard", kinds=("facts", "abstain")))
    kinds = {j.kind for j in jobs}
    assert kinds == {"table", "join", "mixed", "abstain"} and sum(j.k for j in jobs) == 20
    assert {t.name for j in jobs if j.kind == "table" for t in j.tables} == {t.name for t in tabs}
    assert all(j.unit is not None for j in jobs if j.kind == "mixed")
    only_judge, notes = d.plan(Options(n=4, kinds=("judge",)))
    assert only_judge and "exact facts" in notes[0]


def test_a_question_on_a_document_and_a_table_needs_the_documents_words_and_names_both_files(tmp_path: Path) -> None:
    tabs = make_tables(tmp_path)
    units = build_units({"policy.md": [Piece(POLICY, None, None, "Large orders")]})
    write = Writer([
        {"question": "How many orders needed a manager's approval under the refund policy?",
         "sql": "SELECT COUNT(*) FROM orders WHERE amount > 300", "evidence": "Orders over 300 EUR"},
        {"question": "How many orders were above the policy's limit for automatic shipping?",
         "sql": "SELECT COUNT(*) FROM orders WHERE amount > 500", "evidence": "Orders over 500 EUR"}])
    d = TableDrafter([by_name(tabs, "orders")], runner(tmp_path), units)
    jobs, _ = d.plan(Options(n=10, kinds=("facts",)))
    mixed = next(j for j in jobs if j.kind == "mixed")
    res = d.process(write, mixed, Options(kinds=("facts",)), [], lambda: None)
    assert res.dropped["not found word for word in the text"] == 1  # "500" is not what the policy says
    [item] = res.drafted
    q = d.finalize(item["raw"], "mixed", mixed, "draft-1", Options())
    assert q and q["source"] == "policy.md | orders.csv" and q["group"] == "drafted-doc-and-table"
    assert q["expected"] == "6" and q["evidence"] == ["Orders over 300 EUR"]
    assert "Orders over 300 EUR" in write.prompts[0], "the model saw the document passage"
    alone = Writer([{"question": "How many orders were paid in US dollars?",
                     "sql": "SELECT COUNT(*) FROM orders WHERE currency = 'USD'"}])  # nothing in common: no evidence
    [item] = d.process(alone, mixed, Options(kinds=("facts",)), [], lambda: None).drafted
    q = d.finalize(item["raw"], item["kind"], mixed, "draft-2", Options())
    assert q and q["group"] == "drafted-table" and q["source"] == "orders.csv" and q["expected"] == "6"


def test_a_workbook_is_one_table_per_sheet_and_a_join_reaches_the_right_sheets(tmp_path: Path) -> None:
    tabs = make_tables(tmp_path)
    sheets = {t.label: t for t in tabs if t.file == "report.xlsx"}
    assert set(sheets) == {"report.xlsx#Revenue", "report.xlsx#Staff"}
    write = Writer([{"question": "What was the revenue per employee in 2022 in the annual report workbook?",
                     "sql": "SELECT ROUND(r.revenue / s.employees, 4) FROM report_revenue r JOIN report_staff s "
                            "USING (year)"}])
    d = TableDrafter(list(sheets.values()), runner(tmp_path))
    assert [j.kind for j in d.plan(Options(n=2, complexity="hard", kinds=("facts",)))[0]].count("join") == 1
    res = draft_set(write, [], Options(n=2, complexity="hard", kinds=("facts",)), [], drafter=d, workers=1)
    joined = [q for q in res.drafted if q["group"] == "drafted-join"]
    assert joined and all(q["expected"] == fmt(round(120.25 / 315, 4)) for q in joined)
    assert joined[0]["source"] == "report.xlsx"  # one file, two of its sheets
    assert res.dropped["the query did not run"] >= 1  # the same query on one sheet alone cannot reach the other


def test_a_question_the_tables_cannot_answer_is_kept_only_when_the_check_agrees(tmp_path: Path) -> None:
    tabs = make_tables(tmp_path)
    write = Writer([{"question": "What was the profit margin on the orders last year?", "missing": "no cost column"},
                    {"question": "How many orders were placed in euros?", "missing": "nothing"}], wrong=frozenset({2}))
    d = TableDrafter([by_name(tabs, "orders")], runner(tmp_path))
    res = draft_set(write, [], Options(n=2, kinds=("abstain",)), [], drafter=d, workers=1)
    assert [q["kind"] for q in res.drafted] == ["abstain"]
    assert res.drafted[0]["expected"].startswith("The tables cannot answer this: no cost column")
    assert res.dropped["the tables can answer it"] >= 1


def test_documents_and_tables_chosen_together_share_the_questions_in_one_run(tmp_path: Path) -> None:
    tabs = make_tables(tmp_path)
    units = build_units({"policy.md": [Piece(POLICY, None, None, "Large orders")]})
    both = drafter_for(units, tabs, runner(tmp_path), Options(kinds=("facts",)))
    jobs, _ = both.plan(Options(n=10, kinds=("facts",)))
    from rag.eval.table_draft import TableJob

    table_q = sum(j.k for j in jobs if isinstance(j, TableJob))
    # three table files and one short document: the document supports 1 question, the tables take the rest
    assert sum(j.k for j in jobs) == 10 and table_q == 9


@pytest.mark.parametrize(("value", "shown"), [(1859, "1,859"), (1859.0, "1,859"), (2.5, "2.50"), (0.00846, "0.00846"),
                                              (None, "none"), ("gold", "gold")])
def test_result_values_are_written_the_way_an_answer_would(value: Any, shown: str) -> None:
    assert fmt(value) == shown


def test_a_join_draft_whose_query_reads_one_table_is_a_one_table_question(tmp_path: Path) -> None:
    """Q6: kept as a join it named both files, so a right one-table answer failed "cited the right files"."""
    tabs = [by_name(make_tables(tmp_path), n) for n in ("orders", "customers")]
    writer = Writer([{"question": "How many orders were paid in euros according to the orders file?",
                      "sql": "SELECT count(*) FROM orders WHERE currency = 'EUR'"}])

    def write(system: str, prompt: str) -> str:  # only the join job writes it (the prompt allows one table)
        first = not system.startswith("You answer test questions about spreadsheets with SQL")
        return "[]" if first and "needs BOTH tables" not in system else writer(system, prompt)

    d = TableDrafter(tabs, runner(tmp_path))
    opts = Options(n=2, complexity="hard", kinds=("facts",))
    assert "join" in [j.kind for j in d.plan(opts)[0]]
    res = draft_set(write, [], opts, [], drafter=d, workers=1)
    one = [q for q in res.drafted if q["question"].startswith("How many orders were paid in euros")]
    assert one and all(q["group"] == "drafted-table" and q["source"] == "orders.csv" for q in one)
    assert not any(q["group"] == "drafted-join" for q in res.drafted)
