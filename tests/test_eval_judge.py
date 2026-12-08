"""The judge: it only reports which rubric points an answer covers; pass or fail is decided in code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from rag.cli import main
from rag.eval import permission
from rag.eval.judge import Judgment, agreement, build_prompt, decide, judge_answer, judge_run, parse_reply
from rag.eval.labels import export_html, parse_labels, pick_for_labelling
from rag.eval.questions import EvalQuestion, find_set, load_questions, parse_question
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
    assert "every rubric point" in parse_reply(q, reply([True, True])).error
    assert "expected shape" in parse_reply(q, '{"covered": "yes"}').error


def test_the_judge_sees_the_rubric_the_answer_and_the_sources_but_not_the_expected_answer() -> None:
    q = jq(expected="THE SECRET EXPECTED TEXT")
    prompt = build_prompt(q, "my answer", [{"n": 3, "section": "Sec", "snippet": "a snippet"}])
    assert "1. It serves participants directly" in prompt and "my answer" in prompt and "[3] Sec: a snippet" in prompt
    assert "SECRET EXPECTED" not in prompt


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


def test_judge_run_judges_only_explanation_questions_in_parallel_and_stops_when_permission_ends() -> None:
    facts = parse_question({"id": "f1", "question": "q", "must_include": [["x"]]})
    qs = {"j1": jq(), "j2": jq(id="j2"), "f1": facts}
    records = [rec("j1"), rec("j2"), rec("f1")]
    out = judge_run(records, qs, lambda s, u: reply([True, True, False]), workers=3)
    assert set(out) == {("j1", 1), ("j2", 1)} and all(j.verdict == "pass" for j in out.values())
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
    # an answer the judge could not score counts as wrong (dropping it would hide it), and is counted apart
    assert sm["scored_questions"] == 2 and sm["accuracy"] == 0.5 and sm["unscored"] == 0 and sm["judge_failed"] == 1
    assert [r.judged_by for r in scored] == ["m|r1|p1", "m|r1|p1"] and [r.judge_failed for r in scored] == [False, True]
    assert store.answers(run_id)[0].verdict == "unscored", "the recorded answer is never rewritten"


def test_an_answer_the_judge_never_reached_counts_as_wrong(tmp_path: Path) -> None:
    store = ResultStore(tmp_path / "r.sqlite")
    run_id = store.create_run("x", "s", 1, {})
    for qid in ("j1", "j2", "j3"):
        store.add(run_id, rec(qid))
    store.add_judgment(run_id, "j1", 1, "m@medium|r1|p1", {"verdict": "pass"})  # judging stopped after one answer
    sm = summarize(apply_judgments(store.answers(run_id), store.judgments(run_id), "m@medium|r1|p1"))
    assert sm["accuracy"] == 1 / 3 and sm["judge_failed"] == 2
    unjudged = summarize(store.answers(run_id))
    assert unjudged["accuracy"] is None and unjudged["unscored"] == 3, "with no judge at all they stay unscored"


def test_agreement_with_a_person_counts_both_directions_of_error() -> None:
    labels = {("r", "a", 1): "pass", ("r", "b", 1): "fail", ("r", "c", 1): "fail", ("r", "d", 1): "unsure",
              ("r", "e", 1): "pass"}
    judged = {("r", "a", 1): "pass", ("r", "b", 1): "pass", ("r", "c", 1): "fail", ("r", "d", 1): "pass",
              ("r", "e", 1): "fail"}
    ag = agreement(labels, judged)
    assert (ag["compared"], ag["agree"], ag["false_pass"], ag["false_fail"]) == (4, 2, 1, 1)
    assert sorted(ag["disagreements"]) == [("r", "b", 1), ("r", "e", 1)]
    assert agreement({}, judged)["rate"] is None


# ------------------------------------------------------------------------------------------- grading by a person
def test_the_grading_page_hides_the_judge_and_cannot_be_broken_by_the_answer_text() -> None:
    nasty = rec(answer="</script><script>alert(1)</script> & <b>bold</b>")
    page = export_html([("run1", nasty)], {"j1": jq()})
    assert "alert(1)" in page and "</script><script>alert" not in page, "the answer cannot close the script tag"
    assert "verdict" not in page.lower().replace("verdict", "", 0) or "judge" not in page.split("const DATA=")[1][:50]
    assert "Download my grades" in page and "It serves participants directly" in page


def test_labels_are_picked_across_questions_and_read_back_safely() -> None:
    cands = [(f"run{n}", rec(f"q{i}", repeat=n)) for i in range(10) for n in (1, 2, 3)]
    picked = pick_for_labelling(cands, 10)
    assert len(picked) == 10 and len({r.qid for _, r in picked}) == 10, "one answer from each question first"
    assert pick_for_labelling(cands, 10) == picked, "the same pick every time"
    rows = parse_labels(json.dumps([{"run": "r", "qid": "a", "repeat": 1, "label": "PASS"},
                                    {"run": "r", "qid": "b", "repeat": 1, "label": "maybe"}]))
    assert [r["label"] for r in rows] == ["pass"], "an unknown label is dropped"


def test_find_set_looks_a_set_up_by_name() -> None:
    assert find_set("eba-rts-2026-08", REPO / "eval" / "sets") == REPO / "eval" / "sets" / "eba.json"
    assert find_set("no-such-set", REPO / "eval" / "sets") is None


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
