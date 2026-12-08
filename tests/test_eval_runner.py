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
from rag.eval.questions import EvalQuestion, load_questions, load_requires, parse_question, pick, split_of
from rag.eval.results import AnswerRecord, ResultStore, compare, pass_rates, percentile, summarize, verdict
from rag.eval.scoring import norm, page_matches, says_not_in_document, score_answer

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


def test_the_eba_set_is_consistent_with_its_own_checks() -> None:
    name, qs = load_questions(REPO / "eval/sets/eba.json")
    assert name == "eba-rts-2026-08" and len(qs) == 49
    assert {q.kind for q in qs} == {"facts", "abstain", "judge"}
    for q in (q for q in qs if q.kind == "facts"):
        assert score_answer(q, q.expected).verdict == "pass", f"{q.id}: its own expected answer fails its check"
    for q in (q for q in qs if q.kind == "abstain"):
        assert score_answer(q, "The document does not state this.").verdict == "pass"
        assert score_answer(q, "The penalty is a fine of 5 million euros.").verdict == "fail"
    assert pick(qs, split="test") and pick(qs, groups={"calculation"}, limit=2)[0].group == "calculation"


# ------------------------------------------------------------------------------------------ scoring
def test_matching_ignores_formatting_but_not_content() -> None:
    assert norm("**EUR 1,000** million") == "eur 1000 million" and norm("5 %") == "5%"
    assert norm("<think>maybe 60 million</think>The answer") == "the answer"
    q = fq()
    assert score_answer(q, "The requirement is **60 million** euros.").verdict == "pass"
    assert score_answer(q, "The requirement is 600 thousand.").verdict == "fail"
    assert score_answer(q, "").verdict == "error" and score_answer(q, "x", error="boom").verdict == "error"


def test_every_group_must_be_met_and_a_forbidden_phrase_fails() -> None:
    q = fq(must=(("alpha",), ("beta", "gamma")), must_not_include=("delta",))
    assert score_answer(q, "alpha and gamma").verdict == "pass"
    assert score_answer(q, "alpha only").missing == ("beta",)
    assert score_answer(q, "alpha beta delta").forbidden == ("delta",)


def test_abstain_questions_pass_only_when_the_answer_says_it_is_not_there() -> None:
    q = EvalQuestion("n", "absent", "Which banks?", kind="abstain")
    assert says_not_in_document("The document doesn't say which banks.")
    assert score_answer(q, "The report is silent. It does not specify any banks.").verdict == "pass"
    assert score_answer(q, "Clearstream and Euroclear offer it.").verdict == "fail"


def test_judge_questions_are_never_scored_here_but_show_anchor_coverage() -> None:
    q = fq(kind="judge", must=(("2a",), ("proportional",)))
    sc = score_answer(q, "Option 2a was chosen.")
    assert sc.verdict == "unscored" and sc.anchors == 0.5


def test_citation_pages_are_checked_separately_from_correctness() -> None:
    q = fq(pages=(14, 15), source="EBA")
    assert page_matches(q, [{"path": "x/EBA-RTS.pdf", "page_start": 14, "page_end": 14}]) is True
    assert page_matches(q, [{"path": "x/EBA-RTS.pdf", "page_start": 13, "page_end": 14}]) is True
    assert page_matches(q, [{"path": "x/EBA-RTS.pdf", "page_start": 20, "page_end": 20}]) is False
    assert page_matches(q, [{"path": "other.pdf", "page_start": 14, "page_end": 14}]) is False
    assert page_matches(q, []) is False and page_matches(fq(), []) is None
    sc = score_answer(q, "60 million", [{"path": "EBA.pdf", "page_start": 30, "page_end": 30}])
    assert sc.verdict == "pass" and sc.page_ok is False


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
    assert len(rows) == 4 and {r.verdict for r in rows} == {"pass"} and store.run(rid)["status"] == "done"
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
    assert [r.verdict for r in store.answers(rid)] == ["pass", "error", "pass"] and store.run(rid)["status"] == "done"


# ------------------------------------------------------------------------------------------ keys never leak
def test_the_run_fingerprint_has_no_secret_in_it() -> None:
    setup = ModelSetup(provider="openai_compatible", model="m1", api_key="sk-TOPSECRET", base_url="https://u:pw@h/v1")
    settings = Settings(voyage_api_key="pa-VOYAGESECRET", cohere_api_key="co-SECRET", qdrant_api_key="qd-SECRET",
                        reranker="voyage", voyage_rerank_model="rerank-2.5")
    text = json.dumps(make_fingerprint(setup, settings, "answer.v4", "abc123"))
    for secret in ("TOPSECRET", "VOYAGESECRET", "co-SECRET", "qd-SECRET", "u:pw", "https://"):
        assert secret not in text
    assert "m1" in text and "rerank-2.5" in text and "answer.v4" in text


def test_a_regex_phrase_keeps_a_number_from_matching_inside_a_longer_one() -> None:
    q = fq(must=((r"re:(?<![\d/.])14(?![\d/])",),))
    assert score_answer(q, "Articles 14, 24 and 38").verdict == "pass"
    assert score_answer(q, "Regulation 2014/909 and 140 items").verdict == "fail"


# ------------------------------------------------------------------------------------------ all the shipped sets
SETS = sorted((REPO / "eval" / "sets").glob("*.json"))


@pytest.mark.parametrize("path", SETS, ids=lambda p: p.stem)
def test_every_shipped_set_is_valid_and_agrees_with_its_own_checks(path: Path) -> None:
    from rag.eval.questions import load_requires

    name, qs = load_questions(path)
    assert qs and load_requires(path), f"{path.name}: needs questions and the files it requires"
    for q in qs:
        if q.kind == "facts":
            assert score_answer(q, q.expected).verdict == "pass", f"{q.id}: its own expected answer fails its check"
        if q.kind == "abstain":
            assert score_answer(q, "The document does not state this.").verdict == "pass"
            assert score_answer(q, "It is exactly 42 euros.").verdict == "fail"
    assert len({q.id for q in qs}) == len(qs)
    assert {q.which_split() for q in qs} == {"dev", "test"}, f"{path.name}: both splits should have questions"


def test_the_ids_are_unique_across_all_sets() -> None:
    ids = [q.id for p in SETS for q in load_questions(p)[1]]
    assert len(ids) == len(set(ids)) and len(ids) >= 100


def test_a_refusal_in_other_words_still_counts_as_not_in_the_document() -> None:
    q = EvalQuestion("n", "csv-refuse", "What is the margin?", kind="abstain")
    assert score_answer(q, "This cannot be answered: there is no cost or margin column.").verdict == "pass"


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


def test_a_refusal_is_recognised_however_it_is_worded_but_a_real_answer_is_not() -> None:
    from rag.eval.scoring import says_not_in_document

    refusals = [
        "The Regulation does not fix a calendar date: Article 2 says it enters into force on the twentieth day.",
        "No calendar date is given. It enters into force on the twentieth day after publication.",
        "The report doesn't name them. It only says six responses were received.",
        "The available sources do not contain a euro figure for any named CSD.",
        "I could not identify the six organisations.",
        "The Regulation has no fixed calendar date yet; the signature date is not yet fixed.",
        "Short answer: the sources I can reach don't name any specific banks.",
        "The Regulation has no fixed calendar date yet: it is still a draft.",
    ]
    answers = [
        "The surcharge is 12 million euros.",
        "The Regulation enters into force on 5 May 2027.",
        "Which service are you referring to? Could you tell me the document where it was mentioned?",
        "Physical goods can be returned within 45 days of delivery.",
    ]
    assert all(says_not_in_document(x) for x in refusals), [x for x in refusals if not says_not_in_document(x)]
    assert not any(says_not_in_document(x) for x in answers), [x for x in answers if says_not_in_document(x)]
