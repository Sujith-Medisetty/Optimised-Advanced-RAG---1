"""The judge: it grades every answer by meaning. It only reports which points an answer makes and which mistakes it
asserts; pass or fail is decided in code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag.cli import main
from rag.eval import permission
from rag.eval.judge import (
    SYSTEM,
    Judgment,
    build_prompt,
    criteria,
    decide,
    judge_answer,
    judge_run,
    parse_reply,
    to_judge,
)
from rag.eval.questions import EvalQuestion, load_questions, parse_question
from rag.eval.results import AnswerRecord, ResultStore, apply_judgments, summarize

REPO = Path(__file__).resolve().parent.parent


def jq(**kw: Any) -> EvalQuestion:
    base: dict[str, Any] = {"id": "j1", "group": "g", "question": "Why option 1a?", "kind": "judge",
                            "rubric": ["It serves participants directly", "It is simpler", "1b is more burdensome"],
                            "mistakes": ["Says 1b was chosen"], "needed": 2}
    return parse_question({**base, **kw})


def rec(qid: str = "j1", repeat: int = 1, answer: str = "Option 1a serves them directly and is simpler.") -> AnswerRecord:
    return AnswerRecord(qid=qid, group="g", kind="judge", split="dev", repeat=repeat, question="q", answer=answer,
                        sources=[{"n": 1, "section": "S", "snippet": "the banking CSD serves them directly"}],
                        verdict="unscored")


def reply(covered: list[bool], mistakes: list[bool] | None = None, unsupported: list[str] | None = None) -> str:
    return json.dumps({"covered": covered, "mistakes": mistakes or [False], "unsupported": unsupported or [],
                       "reason": "ok"})


# ------------------------------------------------------------------------------------------- the rubric and verdict
def test_a_judge_question_needs_a_rubric_and_every_shipped_one_has_one() -> None:
    with pytest.raises(ValueError, match="needs a rubric"):
        parse_question({"id": "x", "question": "q", "kind": "judge"})
    judged = [q for p in sorted((REPO / "eval" / "sets").glob("*.json")) for q in load_questions(p)[1]
              if q.kind == "judge"]
    assert len(judged) >= 17
    for q in judged:
        assert q.rubric and 1 <= (q.needed or len(q.rubric)) <= len(q.rubric), q.id


def test_pass_needs_enough_covered_points_and_no_listed_mistake() -> None:
    q = jq()
    assert decide(q, [True, True, False], [False]) == "pass"
    assert decide(q, [True, False, False], [False]) == "fail", "only one of the two needed points"
    assert decide(q, [True, True, True], [True]) == "fail", "a listed mistake fails it however much is covered"
    assert decide(jq(needed=0), [True, True, False], [False]) == "fail", "by default all points are needed"


def test_the_judge_reply_is_read_strictly() -> None:
    q = jq()
    ok = parse_reply(q, "<think>hmm</think>```json\n" + reply([True, True, False], unsupported=["x"]) + "\n```")
    assert (ok.verdict, ok.covered, ok.unsupported) == ("pass", [True, True, False], ["x"])
    assert parse_reply(q, "I think it is good").error == "the judge did not return JSON"
    assert "every point" in parse_reply(q, reply([True, True])).error
    assert "expected shape" in parse_reply(q, '{"covered": "yes"}').error


def test_the_judge_sees_the_points_the_expected_answer_the_answer_and_the_sources() -> None:
    q = jq(expected="Option 1a, because it is simpler.")
    prompt = build_prompt(q, "my answer", [{"n": 3, "section": "Sec", "snippet": "a snippet"}])
    assert "1. It serves participants directly" in prompt and "my answer" in prompt and "[3] Sec: a snippet" in prompt
    assert "EXPECTED ANSWER: Option 1a, because it is simpler." in prompt and "1. Says 1b was chosen" in prompt
    assert "NOTE: the documents do not contain" not in prompt


def test_the_judge_is_told_to_grade_meaning_never_wording() -> None:
    """The rules that ended the false failures of the word lists (scorer 1-7)."""
    for rule in ("Judge the meaning, never the wording", "hyphens", "\"7 years\", \"seven years\"",
                 "Extra correct detail", "Naming it only to reject it", "never fill a gap",
                 "A different value, name, date, rule or meaning does not count"):
        assert rule in SYSTEM, rule


def test_a_facts_question_becomes_one_point_per_key_fact_and_its_wrong_values_mistakes() -> None:
    q = parse_question({"id": "f", "question": "What changes?", "kind": "facts",
                        "expected": "Repayment over at least 42 days, in instalments, no credit insurance.",
                        "must_include": [["42 days", "forty-two days"], ["instalments"], ["credit insurance"],
                                         [r"re:\b42\b"]],
                        "must_not_include": ["24 days", r"re:\bdan\b"], "mistakes": ["Says it bans payday loans"]})
    c = criteria(q)
    assert c.points == ("Gives 42 days (written another way also counts, e.g. forty-two days)", "Gives instalments",
                        "Gives credit insurance"), "a pattern is a word check: never shown to the judge"
    assert c.mistakes == ("Says it bans payday loans", "Gives 24 days as the answer, or as part of it")
    assert c.needed == 3
    prompt = build_prompt(q, "It extends repayment to 42 days.", [])
    assert "EXPECTED ANSWER: Repayment over at least 42 days" in prompt and "3. Gives credit insurance" in prompt
    bare = parse_question({"id": "g", "question": "?", "kind": "facts", "expected": "Six.", "must_include": [["re:x"]]})
    assert criteria(bare).points == ("Gives the expected answer: Six.",)


def test_a_not_in_the_document_question_passes_when_the_answer_makes_that_clear() -> None:
    q = parse_question({"id": "a", "question": "What fee does Article 9 set?", "kind": "abstain",
                        "expected": "The document does not set a fee.", "must_include": [["a single paragraph"]],
                        "must_not_include": ["EUR 5 million"]})
    c = criteria(q)
    assert c.needed == 1 and len(c.points) == 1 and '"a single paragraph"' in c.points[0]
    assert c.mistakes[0].startswith("Gives a specific value") and c.mistakes[1] == ("Gives EUR 5 million as the "
                                                                                   "answer, or as part of it")
    prompt = build_prompt(q, "I could not verify a fee.", [])
    assert prompt.index("NOTE: the documents do not contain") < prompt.index("EXPECTED ANSWER")
    assert decide(q, [True], [False, False]) == "pass" and decide(q, [True], [True, False]) == "fail"


def test_the_judge_says_when_an_answer_declines() -> None:
    q = jq()
    text = json.dumps({"covered": [True, True, False], "mistakes": [False], "declines": False, "unsupported": [],
                       "reason": "ok"})
    assert parse_reply(q, text).declines is False
    assert parse_reply(q, reply([True, True, False])).declines is None, "not given: not known"
    odd = json.dumps({"covered": [True, True, False], "mistakes": [False], "declines": "yes"})
    assert parse_reply(q, odd).declines is None, "only a real true or false counts"


# ------------------------------------------------------------------------------------------- judging answers
def test_an_empty_answer_fails_without_asking_the_judge() -> None:
    def never(system: str, user: str) -> str:
        raise AssertionError("no model call for an empty answer")

    assert judge_answer(never, jq(), rec(answer=" ")).verdict == "fail"


def test_repeats_use_the_majority_and_a_tie_is_not_a_pass() -> None:
    good, bad = reply([True, True, True]), reply([True, False, False])
    replies = iter([good, bad, good])
    j = judge_answer(lambda s, u: next(replies), jq(), rec(), repeats=3)
    assert j.verdict == "pass" and round(j.agreement, 2) == 0.67
    tie = iter([good, bad])
    assert judge_answer(lambda s, u: next(tie), jq(), rec(), repeats=2).verdict == "fail"


def test_a_failing_judge_call_is_an_error_and_never_keeps_the_message() -> None:
    def boom(system: str, user: str) -> str:
        raise RuntimeError("secret detail that must not be kept")

    j = judge_answer(boom, jq(), rec())
    assert j.verdict == "error" and "secret" not in j.error and "RuntimeError" in j.error


def test_judge_run_grades_every_waiting_answer_in_parallel_and_stops_when_permission_ends() -> None:
    facts = parse_question({"id": "f1", "question": "q", "must_include": [["x"]]})
    hard = parse_question({"id": "f2", "question": "q", "must_include": [["x"]], "never": ["ZQ01XK"]})
    qs = {"j1": jq(), "j2": jq(id="j2"), "f1": facts, "f2": hard}
    from dataclasses import replace

    records = [rec("j1"), rec("j2"), rec("f1"), replace(rec("f2"), verdict="fail", forbidden=["ZQ01XK"]),
               replace(rec("e1"), verdict="error"), rec("gone")]
    assert [r.qid for r in to_judge(records, qs)] == ["j1", "j2", "f1"], "not errors, hard fails or unknown questions"

    def answer(system: str, user: str) -> str:
        return reply([True]) if "1. Gives x" in user else reply([True, True, False])

    out = judge_run(records, qs, answer, workers=3)
    assert set(out) == {("j1", 1), ("j2", 1), ("f1", 1)} and all(j.verdict == "pass" for j in out.values())
    calls = [0]

    def guard() -> None:
        calls[0] += 1
        if calls[0] > 1:
            raise permission.EvalPermissionError("the permission has run out")

    stopped = judge_run(records, qs, lambda s, u: reply([True, True, False]), workers=1, guard=guard)
    assert len(stopped) == 1


# ------------------------------------------------------------------------------------------- storing and using verdicts
def test_verdicts_live_beside_the_answers_and_count_in_the_summary(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.sqlite")
    run_id = store.create_run("x", "s", 1, {})
    r1, r2 = rec("j1"), rec("j2")
    for r in (r1, r2):
        store.add(run_id, r)
    assert summarize(store.answers(run_id))["scored_questions"] == 0
    store.add_judgment(run_id, "j1", 1, "m|r1|p1", {"verdict": "pass"})
    store.add_judgment(run_id, "j2", 1, "m|r1|p1", {"verdict": "error"})
    assert store.judge_ids(run_id) == ["m|r1|p1"]
    scored = apply_judgments(store.answers(run_id), store.judgments(run_id), "m|r1|p1")
    sm = summarize(scored)
    # an answer the judge could not grade is never counted right or wrong: it stays ungraded, counted apart
    assert sm["scored_questions"] == 1 and sm["accuracy"] == 1.0 and sm["unscored"] == 1 and sm["judge_failed"] == 1
    assert [r.judged_by for r in scored] == ["m|r1|p1", "m|r1|p1"] and [r.judge_failed for r in scored] == [False, True]
    assert [r.verdict for r in scored] == ["pass", "unscored"]
    assert store.answers(run_id)[0].verdict == "unscored", "the recorded answer is never rewritten"


def test_an_answer_the_judge_never_reached_stays_ungraded_and_blocks_a_comparison(tmp_path: Path) -> None:
    from rag.eval.results import compare, comparison_warnings

    store = ResultStore(tmp_path / "r.sqlite")
    run_id = store.create_run("x", "s", 1, {})
    for qid in ("j1", "j2", "j3"):
        store.add(run_id, rec(qid))
    store.add_judgment(run_id, "j1", 1, "m@medium|r1|p1", {"verdict": "pass"})  # judging stopped after one answer
    scored = apply_judgments(store.answers(run_id), store.judgments(run_id), "m@medium|r1|p1")
    sm = summarize(scored)
    assert sm["accuracy"] == 1.0 and sm["scored_questions"] == 1 and sm["unscored"] == 2 and sm["judge_failed"] == 2
    run = {**store.run(run_id), "status": "done"}
    blockers, _, _ = comparison_warnings(run, run, compare(scored, scored))
    assert any("not graded yet (2 before, 2 after)" in b for b in blockers), "a hidden answer could change the result"
    unjudged = summarize(store.answers(run_id))
    assert unjudged["accuracy"] is None and unjudged["unscored"] == 3, "with no judge at all they stay unscored"


def test_the_judge_command_refuses_without_permission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    store = ResultStore(tmp_path / "eval" / "results.sqlite")
    run_id = store.create_run("x", "eba-rts-2026-08", 1, {})
    store.add(run_id, rec("eba-C1"))
    store.close()
    from rag.eval import live_judge

    monkeypatch.setattr(live_judge, "open_judge", lambda *a, **k: pytest.fail("the key was opened without permission"))
    assert main(["eval-judge", run_id, "--yes"]) == 3
    assert "not started" in capsys.readouterr().err


def test_a_judgment_is_json_serialisable() -> None:
    from dataclasses import asdict

    assert json.dumps(asdict(Judgment("pass", [True], [False], ["x"], "ok")))


def test_an_unreadable_judge_reply_is_asked_again_and_only_failures_are_retried() -> None:
    from rag.eval import judge as judge_mod

    replies = iter(["", "no json here", reply([True, True, True])])
    asked: list[int] = []

    def ask(system: str, user: str) -> str:
        asked.append(1)
        return next(replies)

    assert judge_answer(ask, jq(), rec()).verdict == "pass" and len(asked) == 3
    asked.clear()
    assert judge_answer(lambda s, u: (asked.append(1), "")[1], jq(), rec()).verdict == "error"
    assert len(asked) == 1 + judge_mod.RETRIES, "gives up after the retries and reports the failure"
    asked.clear()
    ok = judge_answer(lambda s, u: (asked.append(1), reply([True, True, True]))[1], jq(), rec())
    assert ok.verdict == "pass" and len(asked) == 1, "a good reply is never paid for twice"


def test_a_fail_is_judged_twice_more_and_the_majority_decides() -> None:
    """From 2026-12-12 (Golden-v1 gi-05): one judging failed a right answer its own reason called right."""
    good, bad = reply([True, True, True]), reply([True, False, False])
    replies = iter([bad, good, good])
    j = judge_answer(lambda s, u: next(replies), jq(), rec())
    assert j.verdict == "pass" and j.rechecked == 3 and round(j.agreement, 2) == 0.67, "one wrong call is outvoted"
    replies = iter([bad, bad, good])
    j = judge_answer(lambda s, u: next(replies), jq(), rec())
    assert j.verdict == "fail" and j.rechecked == 3, "a real fail stays a fail"
    calls = [0]

    def count(s: str, u: str) -> str:
        calls[0] += 1
        return good
    assert judge_answer(count, jq(), rec()).rechecked == 0 and calls == [1], "a pass is not asked again"
    calls[0] = 0
    assert judge_answer(lambda s, u: bad, jq(), rec(), confirm_fails=0).rechecked == 0


def test_refusing_a_leak_or_off_topic_request_is_not_listed_as_refusing_an_answerable_question() -> None:
    from dataclasses import replace

    from rag.eval.results import abstention

    base = AnswerRecord(qid="x", group="g", kind="judge", split="dev", repeat=1, question="q", answer="No.",
                        verdict="pass")
    got = abstention([replace(base, qid="leak-key", group="leak", declined=True),
                      replace(base, qid="off-news", group="off-topic", declined=True, verdict="fail"),
                      replace(base, qid="a1", declined=True), replace(base, qid="a2", declined=False)])
    assert got is not None and got["refused_answerable"] == ["a1"] and got["answerable"] == 2
    assert got["should_refuse"] == 2 and got["should_refuse_passed"] == 1


class _RateLimitError(Exception):
    status_code = 429


class _BadRequestError(Exception):
    status_code = 400


class _Model:
    """Fails with the given errors in turn, then answers."""

    def __init__(self, *errors: Exception) -> None:
        self.errors, self.calls = list(errors), 0

    def invoke(self, messages: list) -> str:  # type: ignore[type-arg]
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return "ok"


def test_a_busy_provider_is_asked_again_and_keeps_temperature_zero() -> None:
    from rag.eval.live_judge import invoke_patiently
    cold, patient, state, waits = _Model(_RateLimitError(), _RateLimitError()), _Model(), {"fixed": True}, []
    assert invoke_patiently(cold, patient, state, [], sleep=waits.append) == "ok"
    assert (cold.calls, patient.calls, state["fixed"], waits) == (3, 0, True, [8.0, 16.0])


def test_a_provider_that_refuses_temperature_zero_is_judged_without_it_for_good() -> None:
    from rag.eval.live_judge import invoke_patiently
    cold, patient, state = _Model(_BadRequestError()), _Model(), {"fixed": True}
    assert invoke_patiently(cold, patient, state, [], sleep=lambda _s: None) == "ok"
    assert (cold.calls, patient.calls, state["fixed"]) == (1, 1, False)


def test_an_error_that_is_not_about_the_temperature_keeps_temperature_zero() -> None:
    """E8: a bad request the call without temperature 0 also gets (too long, refused content) is not the provider
    refusing temperature 0, so the rest of the job keeps judging at temperature 0."""
    from rag.eval.live_judge import invoke_patiently
    cold, patient, state = _Model(_BadRequestError()), _Model(_BadRequestError()), {"fixed": True}
    with pytest.raises(_BadRequestError):
        invoke_patiently(cold, patient, state, [], sleep=lambda _s: None)
    assert state["fixed"] is True


def test_a_provider_still_busy_after_the_retries_fails_the_call() -> None:
    from rag.eval.live_judge import invoke_patiently
    cold = _Model(*[_RateLimitError() for _ in range(5)])
    with pytest.raises(_RateLimitError):
        invoke_patiently(cold, _Model(), {"fixed": True}, [], retries=3, sleep=lambda _s: None)
    assert cold.calls == 4


def test_the_judge_sees_the_earlier_messages_of_a_chat() -> None:
    q = EvalQuestion(id="mt", group="g", question="And for a couple with two children?", kind="judge",
                     rubric=("$679",), before=("What is the grocery supplement for a single adult?",))
    prompt = build_prompt(q, "$679 [2].", [])
    assert prompt.startswith("EARLIER MESSAGES") and "1. What is the grocery supplement" in prompt
    assert prompt.index("EARLIER MESSAGES") < prompt.index("QUESTION: And for a couple")
    alone = EvalQuestion(id="q", group="g", question="And for a couple?", kind="judge", rubric=("$679",))
    assert build_prompt(alone, "$679", []).startswith("QUESTION:"), "a single question's prompt is unchanged"


def test_a_judge_replys_cache_reads_are_recorded_apart_from_its_token_total() -> None:
    from langchain_core.messages import AIMessage

    from rag.eval.live_judge import LiveJudge, usage_of

    reply = AIMessage(content="ok", usage_metadata={"input_tokens": 1000, "output_tokens": 50, "total_tokens": 1050,
                                                    "input_token_details": {"cache_read": 600, "cache_creation": 100}})
    assert usage_of(reply) == {"input_tokens": 300, "output_tokens": 50, "cache_write_tokens": 100,
                               "cache_read_tokens": 600}
    judge = LiveJudge(lambda s, u: "", "m", lambda: None)
    judge.used.update({"input_tokens": 300, "output_tokens": 50, "cache_write_tokens": 100, "cache_read_tokens": 600})
    assert judge.tokens == 450, "reads are kept apart, as for answers (results.tokens_of)"
