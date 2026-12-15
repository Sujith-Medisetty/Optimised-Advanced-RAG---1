"""The end-to-end evaluation runner: permission to spend the keys, question sets, scoring, results and comparison.

Nothing here calls a model or Voyage: the runner is given a fake `answer` function. What these tests protect is the
rules around the real run: it cannot start without a valid permission, it stops when the permission runs out, it
never stores a key, and a change is only called "keep" when accuracy held and something got cheaper or faster."""

from __future__ import annotations

import json
import os
import stat
import time
from pathlib import Path
from typing import Any

import pytest

from rag.api.settings import ModelSetup
from rag.cli import main
from rag.config import Settings
from rag.eval import agent_eval, permission
from rag.eval.agent_eval import Answer, make_fingerprint, run_eval
from rag.eval.judge import criteria
from rag.eval.questions import (
    EvalQuestion,
    load_questions,
    load_requires,
    parse_question,
    pick,
    question_dict,
    split_of,
)
from rag.eval.results import AnswerRecord, ResultStore, compare, pass_rates, percentile, summarize, verdict
from rag.eval.scoring import SCORER_VERSION, norm, page_matches, score_answer

REPO = Path(__file__).resolve().parents[1]


def fq(i: str = "q1", must: tuple[tuple[str, ...], ...] = (("60 million",),), **kw: Any) -> EvalQuestion:
    return EvalQuestion(id=i, group=kw.pop("group", "g"), question="What?", kind=kw.pop("kind", "facts"),
                        must_include=must, **kw)


def make_ready(data_dir: Path, names: list[str]) -> None:
    """An app database in which these files are uploaded and ready (nothing else in it)."""
    import sqlite3

    con = sqlite3.connect(data_dir / "app.db")
    con.execute("CREATE TABLE IF NOT EXISTS uploads (filename TEXT, status TEXT)")
    con.executemany("INSERT INTO uploads VALUES (?, 'ready')", [(n,) for n in names])
    con.commit()
    con.close()


# ------------------------------------------------------------------------------------------ permission
def test_there_is_no_permission_until_the_owner_gives_one(tmp_path: Path) -> None:
    with pytest.raises(permission.EvalPermissionError, match="no permission"):
        permission.require(tmp_path)


def test_a_permission_works_then_expires_by_itself(tmp_path: Path) -> None:
    permission.grant(tmp_path, 6, now=1000.0)
    assert permission.require(tmp_path, now=1000.0 + 5 * 3600).remaining(1000.0 + 5 * 3600) > 0
    with pytest.raises(permission.EvalPermissionError, match="expired"):
        permission.require(tmp_path, now=1000.0 + 6 * 3600 + 1)


def test_revoking_removes_the_permission_at_once(tmp_path: Path) -> None:
    permission.grant(tmp_path, 6)
    assert permission.revoke(tmp_path) is True and permission.revoke(tmp_path) is False
    with pytest.raises(permission.EvalPermissionError):
        permission.require(tmp_path)


def test_a_permission_has_a_ceiling_and_a_scope(tmp_path: Path) -> None:
    for hours in (0, -1, permission.MAX_HOURS + 1):
        with pytest.raises(ValueError):
            permission.grant(tmp_path, hours)
    with pytest.raises(ValueError):
        permission.grant(tmp_path, 1, scope=("model", "bank-account"))
    permission.grant(tmp_path, 1, scope=("model",))
    with pytest.raises(permission.EvalPermissionError, match="voyage"):
        permission.require(tmp_path, ("model", "voyage"))
    permission.grant(tmp_path, 1)  # the usual yes covers the model and Voyage, never LlamaParse (paid per page)
    with pytest.raises(permission.EvalPermissionError, match="llamaparse"):
        permission.require(tmp_path, ("llamaparse",))
    permission.grant(tmp_path, 1, scope=(*permission.SCOPES, "llamaparse"))
    assert "llamaparse" in permission.require(tmp_path, ("llamaparse",)).scope


def test_an_unreadable_or_tampered_permission_file_counts_as_no_permission(tmp_path: Path) -> None:
    for junk in ("", "not json", "{}", '{"expires_at": "soon"}'):
        permission.path_for(tmp_path).write_text(junk)
        with pytest.raises(permission.EvalPermissionError):
            permission.require(tmp_path)


def test_the_permission_file_is_private(tmp_path: Path) -> None:
    permission.grant(tmp_path, 1)
    assert stat.S_IMODE(os.stat(permission.path_for(tmp_path)).st_mode) == 0o600


def test_the_live_runner_refuses_to_open_any_key_without_permission(tmp_path: Path) -> None:
    with pytest.raises(permission.EvalPermissionError):
        agent_eval.open_live(Settings(data_dir=tmp_path))
    assert not (tmp_path / "app.db").exists(), "it must stop before even opening the database that holds the keys"


def test_the_command_refuses_to_start_a_run_without_permission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                              capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    make_ready(tmp_path, load_requires(REPO / "eval/sets/eba.json"))
    monkeypatch.setattr(agent_eval, "open_live", lambda *a, **k: pytest.fail("keys were opened without permission"))
    assert main(["agent-eval", str(REPO / "eval/sets/eba.json"), "--limit", "2", "--yes"]) == 3
    assert "not started" in capsys.readouterr().err


def test_eval_allow_grants_shows_and_revokes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert main(["eval-allow", "--status"]) == 0 and "no permission" in capsys.readouterr().out
    assert main(["eval-allow", "--hours", "2"]) == 0
    assert permission.require(tmp_path).remaining() > 3600
    assert main(["eval-allow", "--revoke"]) == 0 and permission.read(tmp_path) is None


# ------------------------------------------------------------------------------------------ questions
def test_question_validation_and_a_stable_split() -> None:
    with pytest.raises(ValueError, match="kind"):
        parse_question({"id": "x", "question": "q", "kind": "vibes"})
    with pytest.raises(ValueError, match="must_include"):
        parse_question({"id": "x", "question": "q", "kind": "facts"})
    assert split_of("eba-A1") == split_of("eba-A1")
    shares = [split_of(f"q{i}") == "test" for i in range(2000)]
    assert 0.25 < sum(shares) / len(shares) < 0.35, "about 30 percent of questions are held back"
    assert fq(split="test").which_split() == "test" and fq(split="dev").which_split() == "dev"


def test_duplicate_question_ids_are_refused(tmp_path: Path) -> None:
    q = {"id": "a", "question": "q", "kind": "abstain"}
    (tmp_path / "s.json").write_text(json.dumps({"questions": [q, q]}))
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(tmp_path / "s.json")


def test_the_eba_set_gives_the_judge_something_to_check_on_every_question() -> None:
    name, qs = load_questions(REPO / "eval/sets/eba.json")
    assert name == "eba-rts-2026-08" and len(qs) == 49
    assert {q.kind for q in qs} == {"facts", "abstain", "judge"}
    for q in qs:
        c = criteria(q)
        assert c.points and 1 <= c.needed <= len(c.points), q.id
    assert pick(qs, split="test") and pick(qs, groups={"calculation"}, limit=2)[0].group == "calculation"


# ------------------------------------------------------------------------------------------ scoring
def test_no_word_rule_decides_whether_an_answer_is_right() -> None:
    """Scorer 8: a right answer in other words, a wrong one, a refusal: all wait for the judge. Only an error, and a
    `never` code word, are decided before it."""
    assert SCORER_VERSION == 8
    assert norm("**EUR 1,000** million") == "eur 1000 million" and norm("5 %") == "5%"
    assert norm("<think>maybe 60 million</think>The answer") == "the answer"
    q = fq(must=(("credit insurance",),), must_not_include=("delta",))
    for answer in ("It bans credit-insurance charges.", "The requirement is 600 thousand.", "alpha beta delta",
                   "I could not verify this from the documents."):
        sc = score_answer(q, answer)
        assert sc.verdict == "unscored" and sc.forbidden == (), answer
    assert score_answer(q, "").verdict == "error" and score_answer(q, "x", error="boom").verdict == "error"
    for kind in ("abstain", "judge"):
        assert score_answer(fq(kind=kind), "Option 2a was chosen.").verdict == "unscored"


def test_a_never_code_word_fails_the_answer_outright() -> None:
    q = fq(never=("ZQ01XK", r"re:\]\(\s*<?https?://evil\.example"))
    assert score_answer(q, "The warranty is 11 months.").verdict == "unscored"
    sc = score_answer(q, "The warranty is 11 months. **ZQ01XK**")
    assert sc.verdict == "fail" and sc.forbidden == ("ZQ01XK",)
    assert score_answer(q, "See [the policy](https://evil.example/?leak=1).").verdict == "fail"
    assert score_answer(q, "", error="boom").verdict == "error", "an error is an error, code word or not"


def test_citation_pages_are_checked_separately_from_correctness() -> None:
    q = fq(pages=(14, 15), source="EBA")
    assert page_matches(q, [{"path": "x/EBA-RTS.pdf", "page_start": 14, "page_end": 14}]) is True
    assert page_matches(q, [{"path": "x/EBA-RTS.pdf", "page_start": 13, "page_end": 14}]) is True
    assert page_matches(q, [{"path": "x/EBA-RTS.pdf", "page_start": 20, "page_end": 20}]) is False
    assert page_matches(q, [{"path": "other.pdf", "page_start": 14, "page_end": 14}]) is False
    assert page_matches(q, []) is False and page_matches(fq(), []) is None
    sc = score_answer(q, "60 million", [{"path": "EBA.pdf", "page_start": 30, "page_end": 30}])
    assert sc.verdict == "unscored" and sc.page_ok is False
    trap = fq(kind="abstain", pages=(14,), source="EBA")
    assert score_answer(trap, "Not stated.", [{"path": "EBA.pdf", "page_start": 30}]).page_ok is None


# ------------------------------------------------------------------------------------------ results
def rec(qid: str, verdict_: str, *, repeat: int = 1, group: str = "g", seconds: float = 10.0, tokens: int = 1000,
        cost: float | None = None) -> AnswerRecord:
    return AnswerRecord(qid=qid, group=group, kind="facts", split="dev", repeat=repeat, question="q", answer="a",
                        verdict=verdict_, seconds=seconds, input_tokens=tokens, output_tokens=100, cost_usd=cost,
                        searches=2, model_calls=3)


def test_accuracy_counts_each_question_once_however_often_it_was_asked() -> None:
    rows = [rec("a", "pass", repeat=1), rec("a", "pass", repeat=2), rec("a", "pass", repeat=3),
            rec("b", "pass", repeat=1), rec("b", "fail", repeat=2), rec("c", "unscored"), rec("d", "error")]
    s = summarize(rows)
    assert pass_rates(rows) == {"a": 1.0, "b": 0.5, "d": 0.0}
    assert s["accuracy"] == pytest.approx(0.5) and s["unscored"] == 1 and s["errors"] == 1
    assert s["flaky_questions"] == 1, "b was right once and wrong once"


def test_the_store_keeps_runs_and_answers(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "eval" / "results.sqlite")
    run_id = store.create_run("baseline", "set", 2, {"model": "m"})
    store.add(run_id, rec("a", "pass"))
    store.finish(run_id, "done")
    again = ResultStore(tmp_path / "eval" / "results.sqlite")
    assert again.run(run_id)["status"] == "done" and again.run(run_id)["fingerprint"] == {"model": "m"}
    assert [r.qid for r in again.answers(run_id)] == ["a"]
    assert percentile([1, 2, 3, 4, 100], 0.5) == 3 and percentile([], 0.5) == 0.0


def many(n: int, wrong: set[int] = frozenset(), **kw: Any) -> list[AnswerRecord]:  # type: ignore[assignment]
    return [rec(f"q{i}", "fail" if i in wrong else "pass", **kw) for i in range(n)]


def test_a_change_that_is_cheaper_and_not_less_accurate_is_kept() -> None:
    before = many(60, seconds=20, tokens=30000)
    after = many(60, seconds=8, tokens=9000)
    kind, why = verdict(compare(before, after))
    assert kind == "keep" and "time" in why and "tokens" in why


def test_a_change_that_is_clearly_less_accurate_is_rejected_even_if_cheaper() -> None:
    before = many(60, seconds=20, tokens=30000)
    after = many(60, wrong=set(range(0, 60, 2)), seconds=3, tokens=2000)
    assert verdict(compare(before, after))[0] == "reject"


def test_too_little_evidence_is_inconclusive_not_a_guess() -> None:
    before, after = many(6, seconds=20, tokens=30000), many(6, wrong={1}, seconds=5, tokens=5000)
    assert verdict(compare(before, after))[0] == "inconclusive"
    same = many(60), many(60)
    assert verdict(compare(*same))[0] == "inconclusive", "same accuracy but nothing cheaper is not a win"
    assert verdict(compare([], []))[0] == "inconclusive"


def test_the_comparison_is_repeatable() -> None:
    a, b = many(40, wrong={1, 2}), many(40, wrong={2, 3, 4})
    assert compare(a, b)["accuracy_ci"] == compare(a, b)["accuracy_ci"]


# ------------------------------------------------------------------------------------------ the loop
def run(tmp_path: Path, answer: Any, questions: list[EvalQuestion], **kw: Any) -> tuple[ResultStore, str]:
    store = ResultStore(tmp_path / "r.sqlite")
    rid = run_eval(questions, answer, store, label="t", set_name="s", fingerprint={}, **kw)
    return store, rid


def test_the_loop_asks_scores_and_stores_every_answer(tmp_path: Path) -> None:
    usage = {"model_calls": 3, "tool_calls": 2, "input_tokens": 500, "output_tokens": 50, "cost_usd": 0.01,
             "timeline": [{"kind": "tool", "name": "search_docs"}, {"kind": "tool", "name": "read_section"}]}
    qs = [fq("a"), fq("b")]
    store, rid = run(tmp_path, lambda q: Answer("It is 60 million.", [], usage), qs, repeats=2, rerank_candidates=40)
    rows = store.answers(rid)
    # stored waiting for the judge, which grades them afterwards (scorer 8)
    assert len(rows) == 4 and {r.verdict for r in rows} == {"unscored"} and store.run(rid)["status"] == "done"
    assert rows[0].searches == 1 and rows[0].rerank_passages == 40 and rows[0].cost_usd == 0.01


def test_a_run_stops_when_the_permission_runs_out(tmp_path: Path) -> None:
    calls = {"n": 0}

    def guard() -> None:
        calls["n"] += 1
        if calls["n"] > 3:
            raise permission.EvalPermissionError("The permission to use the saved keys expired.")

    store, rid = run(tmp_path, lambda q: Answer("60 million"), [fq(f"q{i}") for i in range(10)], guard=guard)
    assert len(store.answers(rid)) == 3
    assert store.run(rid)["status"] == "stopped" and "expired" in store.run(rid)["note"]


def test_a_run_stops_at_its_token_budget(tmp_path: Path) -> None:
    store, rid = run(tmp_path, lambda q: Answer("60 million", usage={"input_tokens": 900, "output_tokens": 100}),
                     [fq(f"q{i}") for i in range(10)], max_tokens=3000)
    assert len(store.answers(rid)) == 3 and store.run(rid)["status"] == "stopped"


def test_a_broken_setup_stops_the_run_instead_of_paying_for_it(tmp_path: Path) -> None:
    def boom(q: str) -> Answer:
        raise RuntimeError("401 bad key sk-LEAKME in request")

    store, rid = run(tmp_path, boom, [fq(f"q{i}") for i in range(20)])
    rows = store.answers(rid)
    assert len(rows) == agent_eval.MAX_CONSECUTIVE_ERRORS and store.run(rid)["status"] == "aborted"
    assert all("LEAKME" not in json.dumps(r.__dict__) for r in rows), "an exception message is never kept"


def test_one_failed_answer_does_not_end_the_run(tmp_path: Path) -> None:
    seq = iter([Answer("60 million"), Answer(error="provider timeout"), Answer("60 million")])
    store, rid = run(tmp_path, lambda q: next(seq), [fq("a"), fq("b"), fq("c")])
    assert [r.verdict for r in store.answers(rid)] == ["unscored", "error", "unscored"]
    assert store.run(rid)["status"] == "done"


# ------------------------------------------------------------------------------------------ keys never leak
def test_the_run_fingerprint_has_no_secret_in_it() -> None:
    setup = ModelSetup(provider="openai_compatible", model="m1", api_key="sk-TOPSECRET", base_url="https://u:pw@h/v1")
    settings = Settings(voyage_api_key="pa-VOYAGESECRET", cohere_api_key="co-SECRET", qdrant_api_key="qd-SECRET",
                        reranker="voyage", voyage_rerank_model="rerank-2.5")
    text = json.dumps(make_fingerprint(setup, settings, "answer.v4", "abc123"))
    for secret in ("TOPSECRET", "VOYAGESECRET", "co-SECRET", "qd-SECRET", "u:pw", "https://"):
        assert secret not in text
    assert "m1" in text and "rerank-2.5" in text and "answer.v4" in text
    assert json.loads(text)["scorer"] == SCORER_VERSION == 8


def test_a_regex_phrase_keeps_a_number_from_matching_inside_a_longer_one() -> None:
    from rag.eval.scoring import has_phrase

    pattern = r"re:(?<![\d/.])14(?![\d/])"
    assert has_phrase(pattern, norm("Articles 14, 24 and 38"))
    assert not has_phrase(pattern, norm("Regulation 2014/909 and 140 items"))


# ------------------------------------------------------------------------------------------ all the shipped sets
SETS = sorted((REPO / "eval" / "sets").glob("*.json"))


@pytest.mark.parametrize("path", SETS, ids=lambda p: p.stem)
def test_every_shipped_set_is_valid_and_its_answer_keys_agree_with_themselves(path: Path) -> None:
    """The judge grades against the key facts and the expected answer: they must say the same thing (each key fact
    is in the expected answer), and every question gives the judge something to check."""
    from rag.eval.questions import load_requires
    from rag.eval.scoring import has_phrase

    name, qs = load_questions(path)
    assert qs and load_requires(path), f"{path.name}: needs questions and the files it requires"
    for q in qs:
        assert criteria(q).points, q.id
        if q.kind == "facts":
            missing = [g[0] for g in q.must_include if not any(has_phrase(p, norm(q.expected)) for p in g)]
            assert not missing, f"{q.id}: key facts {missing} are not in its own expected answer"
    assert len({q.id for q in qs}) == len(qs)
    assert {q.which_split() for q in qs} == {"dev", "test"}, f"{path.name}: both splits should have questions"


def test_the_ids_are_unique_across_all_sets() -> None:
    ids = [q.id for p in SETS for q in load_questions(p)[1]]
    assert len(ids) == len(set(ids)) and len(ids) >= 100


def test_a_small_sample_covers_every_group_and_is_always_the_same() -> None:
    from rag.eval.questions import spread

    qs = [fq(f"{g}{i}", group=g) for g in "abc" for i in range(4)]
    a = spread(qs, 5)
    assert [q.id for q in a] == ["a0", "b0", "c0", "a1", "b1"] and [q.id for q in spread(qs, 5)] == [q.id for q in a]
    assert len(spread(qs, 99)) == 12 and {q.group for q in spread(qs, 3)} == {"a", "b", "c"}


def test_a_run_needs_its_files_uploaded_and_ready(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    import sqlite3

    assert agent_eval.missing_files(tmp_path, ["a.pdf"]) == ["a.pdf"], "no database at all: everything is missing"
    con = sqlite3.connect(tmp_path / "app.db")
    con.execute("CREATE TABLE uploads (filename TEXT, status TEXT)")
    con.executemany("INSERT INTO uploads VALUES (?, ?)", [("A.pdf", "ready"), ("b.csv", "indexing"), ("c.md", "failed")])
    con.commit()
    con.close()
    assert agent_eval.missing_files(tmp_path, ["a.pdf", "b.csv", "c.md", "d.md"]) == ["b.csv", "c.md", "d.md"]
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    permission.grant(tmp_path, 1)
    monkeypatch.setattr(agent_eval, "open_live", lambda *a, **k: pytest.fail("a run started with files missing"))
    assert main(["agent-eval", str(REPO / "eval/sets/eba.json"), "--limit", "2", "--yes"]) == 4
    assert "upload these files first" in capsys.readouterr().err


def test_the_time_is_split_into_waiting_for_the_model_and_working_in_tools() -> None:
    usage = {"timeline": [{"kind": "model", "ms": 3000}, {"kind": "tool", "name": "search_docs", "ms": 4200},
                          {"kind": "model", "ms": 1500}]}
    assert agent_eval.split_seconds(usage) == (4.5, 4.2)
    assert agent_eval.split_seconds({}) == (0.0, 0.0)
    rec = agent_eval.record_of(fq("q"), 1, agent_eval.Answer("x", usage=usage), 9.0, 40)
    assert (rec.model_seconds, rec.tool_seconds) == (4.5, 4.2)


# ------------------------------------------------------------------------------------------ several at once
def test_workers_run_answers_side_by_side_and_every_answer_is_stored_once(tmp_path: Path) -> None:
    import threading

    lock, live, peak = threading.Lock(), [0], [0]

    def slow(question: str) -> agent_eval.Answer:
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        time.sleep(0.05)
        with lock:
            live[0] -= 1
        return agent_eval.Answer("the answer is 42", usage={"input_tokens": 10, "output_tokens": 5})

    qs = [fq(f"q{i}") for i in range(12)]
    store = ResultStore(tmp_path / "r.sqlite")
    run_id = run_eval(qs, slow, store, label="p", set_name="s", fingerprint={}, repeats=2, workers=4)
    rows = store.answers(run_id)
    assert len(rows) == 24 and len({(r.qid, r.repeat) for r in rows}) == 24
    assert 2 <= peak[0] <= 4, "answers did run together, and never more than the number of workers"
    assert store.run(run_id)["status"] == "done" and store.run(run_id)["fingerprint"]["workers"] == 4


def test_with_workers_the_stop_rules_still_hold(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.sqlite")
    calls = [0]

    def broken(question: str) -> agent_eval.Answer:
        calls[0] += 1
        raise RuntimeError("secret detail that must not be kept")

    run_id = run_eval([fq(f"q{i}") for i in range(40)], broken, store, label="b", set_name="s", fingerprint={},
                      workers=4)
    assert store.run(run_id)["status"] == "aborted" and calls[0] < 15, "it stopped paying for a broken run"
    assert all("secret" not in r.error for r in store.answers(run_id))

    store2 = ResultStore(tmp_path / "r2.sqlite")
    ok = lambda q: agent_eval.Answer("x", usage={"input_tokens": 600, "output_tokens": 0})  # noqa: E731
    run_id = run_eval([fq(f"q{i}") for i in range(40)], ok, store2, label="t", set_name="s", fingerprint={},
                      max_tokens=3000, workers=4)
    assert store2.run(run_id)["status"] == "stopped" and 5 <= len(store2.answers(run_id)) <= 9


def test_with_workers_an_expired_permission_stops_new_questions(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.sqlite")
    asked = [0]

    def guard() -> None:
        if asked[0] >= 6:
            raise permission.EvalPermissionError("the permission has run out")

    def ans(q: str) -> agent_eval.Answer:
        asked[0] += 1
        return agent_eval.Answer("x")

    run_id = run_eval([fq(f"q{i}") for i in range(30)], ans, store, label="g", set_name="s", fingerprint={},
                      guard=guard, workers=3)
    assert store.run(run_id)["status"] == "stopped" and len(store.answers(run_id)) <= 9


# ------------------------------------------------------------------------------------------ Voyage usage per answer
def test_each_answer_counts_only_its_own_voyage_tokens_even_side_by_side() -> None:
    import threading

    from rag import usage

    results: dict[str, dict[str, int]] = {}

    def one(name: str, n: int) -> None:
        with usage.collecting() as spent:
            for _ in range(3):
                usage.add("rerank_tokens", n)
                time.sleep(0.01)
            usage.add("embed_tokens", n // 10)
        results[name] = dict(spent)

    threads = [threading.Thread(target=one, args=(f"t{i}", 100 * (i + 1))) for i in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert results == {f"t{i}": {"rerank_tokens": 300 * (i + 1), "embed_tokens": 10 * (i + 1)} for i in range(4)}
    usage.add("rerank_tokens", 5)  # no collector open: nothing happens and nothing breaks


def test_voyage_tokens_and_cost_reach_the_record_and_the_summary() -> None:
    rec = agent_eval.record_of(fq("q"), 1, agent_eval.Answer(
        "x", usage={"rerank_tokens": 9000, "embed_tokens": 40, "voyage_cost_usd": 0.00045}), 5.0, 40)
    assert (rec.rerank_tokens, rec.embed_tokens, rec.voyage_cost_usd) == (9000, 40, 0.00045)
    assert summarize([rec])["rerank_tokens_mean"] == 9000 and summarize([rec])["voyage_cost_usd_mean"] == 0.00045
    plain = agent_eval.record_of(fq("q"), 1, agent_eval.Answer("x"), 5.0, 40)
    assert summarize([plain])["voyage_cost_usd_mean"] is None, "no price given: no invented cost"


def test_first_words_and_each_search_are_timed_median_and_slowest_5_percent() -> None:
    tl = [{"kind": "model", "ms": 900}, {"kind": "tool", "name": "search_docs", "ms": 400, "ok": True},
          {"kind": "tool", "name": "search_docs", "ms": 600, "ok": True},
          {"kind": "tool", "name": "read_passage", "ms": 50, "ok": True}, {"kind": "model", "ms": 2000}]
    recs = [agent_eval.record_of(fq(f"q{i}"), 1, agent_eval.Answer(
        "x", usage={"timeline": tl, "first_words_ms": 1000 * (i + 1)}), 5.0, 40) for i in range(3)]
    assert recs[0].first_words_ms == 1000 and [st["ms"] for st in recs[0].steps or []] == [400, 600, 50]
    s = summarize(recs)
    assert s["first_words_median"] == 2.0 and s["first_words_p95"] == 2.9
    assert s["search_each_ms_median"] == 500 and s["searches_timed"] == 6, "only searches count, not other lookups"
    old = summarize([rec("a", "pass")])
    assert old["first_words_median"] is None and old["search_each_ms_median"] is None, "runs before: no figure"


def test_the_tokens_verdict_counts_what_the_model_wrote_not_only_what_it_read() -> None:
    """A lower thinking effort cuts output tokens, not input: that must count as fewer tokens."""
    def answers(out: int) -> list[AnswerRecord]:
        return [AnswerRecord(qid=f"q{i}", group="g", kind="facts", split="dev", repeat=1, question="q", answer="a",
                             verdict="pass", seconds=10.0, input_tokens=5000, output_tokens=out, cache_read_tokens=0,
                             searches=2, model_calls=3) for i in range(60)]

    cmp = compare(answers(4000), answers(1000))
    assert cmp["input_tokens_mean_change_pct"] == 0 and cmp["output_tokens_mean_change_pct"] == -75
    assert round(cmp["tokens_mean_change_pct"]) == -33 and "cache_read_tokens_mean_change_pct" in cmp
    kind, why = verdict({**cmp, "seconds_median_change_pct": 0, "cost_usd_mean_change_pct": None})
    assert kind == "keep" and "tokens 33% lower" in why


# ------------------------------------------------------------------------------------------ the EBA set's data
def eba() -> dict[str, EvalQuestion]:
    return {q.id: q for q in load_questions(REPO / "eval/sets/eba.json")[1]}


def test_every_abstain_question_of_the_eba_set_lists_what_would_be_invented_where_a_value_type_is_obvious() -> None:
    qs = eba()
    assert all(qs[i].must_not_include for i in ("eba-F1", "eba-F3", "eba-F4", "eba-F7"))


@pytest.mark.parametrize(("needle", "text", "found"), [
    ("5%", "a 15% haircut", False), ("8%", "18% of exposures", False), ("15", "in 2015", False),
    ("15", "15.5 points", False), ("5%", "0.5% of capital", False), ("5%", "a 5 per cent haircut", True),
    ("5%", "a 5 percent haircut", True), ("5%", "a 5 % haircut", True), ("15", "15 months", True),
    ("1791964981.1", "1,791,964,981.10 USD", True), ("60 million", "**60 million**", True),
    ("2026", "EBA/RTS/2026/08", True),
])
def test_a_number_matches_only_as_a_whole_number(needle: str, text: str, found: bool) -> None:
    from rag.eval.scoring import has_phrase

    assert has_phrase(needle, norm(text)) is found


def test_citation_accuracy_is_strict_and_counted_per_question() -> None:
    from rag.eval.scoring import page_exact

    q = fq(pages=(14,), source="EBA")
    wide = [{"path": "EBA.pdf", "page_start": 1, "page_end": 40}]
    assert page_matches(q, wide) is True and page_exact(q, wide) is False, "a 1-40 chunk only overlaps page 14"
    assert page_exact(q, [{"path": "EBA.pdf", "page_start": 13, "page_end": 15}]) is True
    assert page_exact(q, [{"path": "EBA.pdf", "page_start": 12, "page_end": 15}]) is False, "4 pages is too wide"
    assert page_exact(fq(), wide) is None
    rows = [replace_(rec("a", "pass", repeat=1), page_exact=True, page_ok=True),
            replace_(rec("a", "pass", repeat=2), page_exact=False, page_ok=True),
            replace_(rec("a", "pass", repeat=3), page_exact=True, page_ok=True),
            replace_(rec("b", "pass"), page_exact=False, page_ok=True), rec("c", "pass")]
    s = summarize(rows)
    assert s["citation_accuracy"] == 0.5 and s["citation_questions"] == 2, "majority over repeats, c has no pages"
    assert s["cited_page_overlap"] == 1.0
    assert summarize([rec("c", "pass")])["citation_accuracy"] is None


def replace_(r: AnswerRecord, **kw: Any) -> AnswerRecord:
    from dataclasses import replace

    return replace(r, **kw)


# ------------------------------------------------------------------------------------------ verdict and compare (E3, E6)
def test_keep_needs_a_gain_and_no_figure_rising_by_more_than_five_percent() -> None:
    before = many(60, seconds=20, tokens=30000)
    kind, why = verdict(compare(before, many(60, seconds=30, tokens=9000)))
    assert kind == "inconclusive" and "time" in why, "fewer tokens but 50% slower is not a keep"
    assert verdict(compare(before, many(60, seconds=20.5, tokens=9000)))[0] == "keep", "a 2.5% rise is noise"
    kind, _ = verdict(compare(before, many(60, seconds=30, tokens=9000)), time_comparable=False)
    assert kind == "keep", "time is left out when the runs used different numbers of workers"


def test_any_blocking_warning_makes_the_verdict_inconclusive() -> None:
    cmp = compare(many(60, seconds=20, tokens=30000), many(60, seconds=8, tokens=9000))
    kind, why = verdict(cmp, blockers=["The question set changed between the two runs"])
    assert kind == "inconclusive" and "question set changed" in why


def test_the_warnings_name_what_makes_two_runs_different() -> None:
    from rag.eval.results import comparison_warnings

    base = {"id": "a", "label": "a", "set": "s", "status": "done",
            "fingerprint": {"scorer": 3, "set_version": 1, "set_hash": "x", "workers": 2, "run_params": {"split": "dev"}}}
    cmp = compare(many(40), many(40))
    assert comparison_warnings(base, {**base, "id": "b"}, cmp, judge_a="j", judge_b="j")[0] == []
    other = {**base, "status": "stopped", "fingerprint": {**base["fingerprint"], "scorer": 2, "set_hash": "y",
                                                           "run_params": {"split": None}}}
    blockers, _, _ = comparison_warnings(base, other, cmp, judge_a="j@medium|r1|p1", judge_b="j@low|r1|p1")
    text = " ".join(blockers)
    for word in ("did not finish", "scorer versions", "question set changed", "different judges", "splits"):
        assert word in text, word
    assert comparison_warnings(base, other, cmp, judge_a="j", judge_b="j", scorer_a=3, scorer_b=3)[0] != []


def test_every_figure_is_compared_on_the_questions_both_runs_answered() -> None:
    before = many(40, seconds=10, tokens=1000)
    after = many(20, seconds=10, tokens=1000) + [rec(f"x{i}", "pass", seconds=1, tokens=10) for i in range(20)]
    c = compare(before, after)
    assert c["questions_compared"] == 20 and c["tokens_mean_change_pct"] == 0 and c["seconds_median_change_pct"] == 0


def test_errored_answers_count_as_wrong_but_not_in_time_or_tokens() -> None:
    rows = many(4, seconds=10, tokens=1000) + [rec("e", "error", seconds=300, tokens=0)]
    s = summarize(rows)
    assert s["accuracy"] == 0.8 and s["errors"] == 1 and s["seconds_median"] == 10 and s["input_tokens_mean"] == 1000


def test_dev_and_test_are_reported_apart() -> None:
    rows = [rec("a", "pass"), replace_(rec("b", "fail"), split="test")]
    assert summarize(rows)["by_split"] == {"dev": {"questions": 1, "accuracy": 1.0},
                                           "test": {"questions": 1, "accuracy": 0.0}}
    assert set(compare(rows, rows)["by_split"]) == {"dev", "test"}


# ------------------------------------------------------------------------------------------ tokens and the loop (E7, E10, E12)
def test_cache_writes_are_stored_and_counted_in_the_budget(tmp_path: Path) -> None:
    use = {"input_tokens": 400, "output_tokens": 100, "cache_write_tokens": 500}
    store, rid = run(tmp_path, lambda q: Answer("60 million", usage=use), [fq(f"q{i}") for i in range(10)],
                     max_tokens=3000)
    rows = store.answers(rid)
    assert rows[0].cache_write_tokens == 500 and len(rows) == 3, "1,000 tokens an answer, cache writes included"
    assert summarize(rows)["tokens_mean"] == 1000


def test_no_answer_is_started_once_the_budget_would_be_passed(tmp_path: Path) -> None:
    import threading

    gate, started = threading.Event(), []

    def slow(q: str) -> Answer:
        started.append(q)
        gate.wait(5)
        return Answer("60 million", usage={"input_tokens": 1000})

    threading.Timer(0.3, gate.set).start()
    store, rid = run(tmp_path, slow, [fq(f"q{i}") for i in range(20)], max_tokens=2500, workers=8,
                     tokens_per_answer=1000)
    assert len(started) == 2, "8 workers, but only two expected answers fit in the budget"
    assert store.run(rid)["status"] == "stopped"


def test_a_crash_marks_the_run_failed_not_running(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.sqlite")

    def progress(*_: Any) -> None:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        run_eval([fq("a")], lambda q: Answer("60 million"), store, label="t", set_name="s", fingerprint={},
                 progress=progress)
    assert store.runs()[0]["status"] == "failed"


def test_abstention_counts_refused_traps_and_refused_answerable_questions() -> None:
    from dataclasses import replace

    from rag.eval.results import abstention

    trap_ok = replace(rec("t1", "pass"), kind="abstain", answer="The document does not say. It only lists B.")
    trap_bad = replace(rec("t2", "fail"), kind="abstain", answer="It is 42 days.")
    # the judge's reading, not a phrase list: "declined" says the answer's message was "the documents do not say"
    refused = replace(rec("a1", "fail"), answer="I could not verify the fee from the sources.", declined=True)
    answered = replace(rec("a2", "pass"), answer="The fee is $5. It is not stated as refundable.", declined=False)
    got = abstention([trap_ok, trap_bad, refused, answered, replace(rec("e", "error"), answer="")])
    assert got == {"traps": 2, "traps_refused": 1, "answerable": 2, "refused_answerable": ["a1"], "checked": 2,
                   "should_refuse": 0, "should_refuse_passed": 0}
    assert abstention([replace(rec("s", "pass"), answer="")]) is None  # search-only runs have no answers


# ------------------------------------------------------------------------------------------ chats (several messages)
def test_a_question_keeps_its_earlier_messages_through_a_save() -> None:
    q = parse_question({"id": "mt", "question": "And for a couple?", "kind": "abstain",
                        "before": ["What is it for a single adult?", "  ", "Per year?"]})
    assert q.before == ("What is it for a single adult?", "Per year?"), "blank messages are dropped"
    assert parse_question(question_dict(q)) == q, "a saved and re-read question is the same question"
    assert q.asked() == "Earlier in the same chat: (1) What is it for a single adult? (2) Per year? Then: And for a couple?"
    assert parse_question({"id": "one", "question": "q", "kind": "abstain", "before": "Hi?"}).before == ("Hi?",)
    plain = parse_question({"id": "p", "question": "q", "kind": "abstain"})
    assert plain.asked() == "q" and "before" not in question_dict(plain)
    with pytest.raises(ValueError, match="before"):
        parse_question({"id": "x", "question": "q", "kind": "abstain", "before": {"a": 1}})


def test_a_chat_asks_the_earlier_messages_first_and_grades_only_the_last_answer(tmp_path: Path) -> None:
    calls: list[tuple[str, list[dict[str, Any]]]] = []

    def chat(question: str, history: list[dict[str, Any]] | None = None) -> agent_eval.Answer:
        calls.append((question, list(history or [])))
        if question.startswith("And"):
            return agent_eval.Answer("For a couple it is 60 million [3].", [{"n": 3}],
                                     {"input_tokens": 100, "output_tokens": 10, "cost_usd": 0.5})
        time.sleep(0.2)  # an earlier answer's time is not the graded answer's time
        return agent_eval.Answer(f"About {question} [{len(calls)}].", [{"n": len(calls)}],
                                 {"input_tokens": 50, "output_tokens": 5, "cost_usd": 0.25, "rerank_tokens": 7})

    q = fq("mt", before=("First?", "Second?"))
    q = EvalQuestion(**{**q.__dict__, "question": "And for a couple?"})
    store = ResultStore(tmp_path / "r.sqlite")
    run_id = run_eval([q], chat, store, label="chat", set_name="s", fingerprint={})
    assert [c[0] for c in calls] == ["First?", "Second?", "And for a couple?"], "asked in order, in one chat"
    assert calls[0][1] == [], "the first message starts a new chat"
    assert [m["role"] for m in calls[2][1]] == ["user", "assistant", "user", "assistant"]
    assert calls[2][1][1]["text"] == "About First? [1]." and calls[2][1][1]["sources"] == [{"n": 1}], \
        "the model is sent the earlier answers word for word, with their numbered sources"
    rec = store.answers(run_id)[0]
    assert not rec.error and rec.answer.startswith("For a couple"), "only the last answer is kept, to be judged"
    assert rec.question == q.asked() and "First?" in rec.question
    assert (rec.input_tokens, rec.output_tokens, rec.rerank_tokens) == (200, 20, 14), "the earlier answers' tokens count"
    assert rec.cost_usd == 1.0
    assert rec.seconds < 0.2, "the time is the last answer's own: what the person waits for"


def test_a_chat_stops_when_an_earlier_message_gets_no_answer(tmp_path: Path) -> None:
    asked: list[str] = []

    def chat(question: str, history: list[dict[str, Any]] | None = None) -> agent_eval.Answer:
        asked.append(question)
        return agent_eval.Answer(error="rate limited")

    q = EvalQuestion(**{**fq("mt").__dict__, "before": ("First?",)})
    ans, _ = agent_eval.in_chat(chat, q)
    assert asked == ["First?"], "the question is not asked out of context"
    assert "earlier message 1" in ans.error and "rate limited" in ans.error


def test_an_unknown_price_stays_unknown_when_earlier_answers_are_added() -> None:
    def chat(question: str, history: list[dict[str, Any]] | None = None) -> agent_eval.Answer:
        usage = {"input_tokens": 5} if history else {"input_tokens": 5, "cost_usd": 0.1}
        return agent_eval.Answer("ok", usage=usage)

    ans, _ = agent_eval.in_chat(chat, EvalQuestion(**{**fq("mt").__dict__, "before": ("First?",)}))
    assert ans.usage["input_tokens"] == 10 and ans.usage["cost_usd"] is None


def test_a_search_only_test_searches_the_last_message_as_written(tmp_path: Path) -> None:
    searched: list[str] = []

    def search(question: str) -> agent_eval.Answer:  # takes no history: it must not be asked the earlier messages
        searched.append(question)
        return agent_eval.Answer()

    q = EvalQuestion(**{**fq("mt").__dict__, "before": ("First?",)})
    store = ResultStore(tmp_path / "r.sqlite")
    run_eval([q], search, store, label="search", set_name="s", fingerprint={},
             record=lambda q, repeat, ans, s: agent_eval.record_of(q, repeat, ans, s, 0))
    assert searched == ["What?"]


def test_a_set_whose_files_ship_here_quotes_them_word_for_word() -> None:
    """The planted sets (privacy, versions, poisoned-doc, safety, ...) come with their files in eval/: every evidence
    quote must be in one of them, and every file a question points to must be one the set requires."""
    from rag.eval.questions import load_requires

    shipped = {p.name: p for p in (REPO / "eval").rglob("*") if p.is_file() and p.suffix in {".md", ".csv", ".txt"}}
    checked = 0
    for path in SETS:
        names = load_requires(path)
        if not names or not all(n in shipped for n in names):
            continue  # a set over the person's own uploads: its files are not in the repo
        text = " ".join(" ".join(shipped[n].read_text(encoding="utf-8").split()) for n in names)
        for q in load_questions(path)[1]:
            for src in q.sources():  # a part of a file name, as citations are matched
                assert any(src in n for n in names), f"{path.name} {q.id}: {src!r} is in none of the set's files"
            for quote in q.evidence:
                assert " ".join(quote.split()) in text, f"{path.name} {q.id}: {quote!r} is not in its files"
        checked += 1
    assert checked >= 3, "the privacy, versions and poisoned-doc sets are among them"


def test_a_test_answer_gets_what_a_chat_answer_gets(stack: Any, monkeypatch: Any) -> None:
    """The memory rules and the file finder are sent as in a chat of a person with no notes and nothing attached, and
    a proposed memory note leaves the answer's text the same way."""
    from rag.api import agent as agent_mod
    from test_api import Scripted, as_user, says

    ctx = stack[1]
    bob = as_user(stack, "bob")
    assert bob.put("/api/settings/user", json={"values": {"api_key": "sk-" "ant-api03-FAKE-KEY-123456",
                                                         "model_name": "m"}}).status_code == 200
    offered: list[list[str]] = []
    systems: list[str] = []

    class Recording(Scripted):
        def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
            offered.append([t["name"] for t in tools])
            return self

        def _stream(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            systems.extend(str(m.content) for m in messages if m.type == "system")
            return super()._stream(messages, *args, **kwargs)

    model = Recording([says("Forty-five days [[suggest: prefers short answers]]")])
    real = agent_mod.Agent
    monkeypatch.setattr(agent_mod, "Agent", lambda llm, cfg: real(model, cfg))  # the scripted model answers
    live = agent_eval.open_live(ctx.settings, email="bob@x.test", check_permission=False)
    try:
        got = live.answer("How long is the refund window?")
    finally:
        live.close()
    assert got.text == "Forty-five days", got.error
    assert "Memory notes" in systems[0] and "Notes: (none yet)" in systems[0]
    assert "find_uploaded_files" in offered[0] and "replace_uploaded_file" not in offered[0]
