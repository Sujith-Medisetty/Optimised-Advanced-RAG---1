"""Drafting questions from whole documents: coverage, grounding, the answer-back check, and honest counting."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

import pytest

from rag.eval.draft import (
    MAX_QUESTIONS,
    Job,
    Options,
    Piece,
    Unit,
    build_units,
    draft_set,
    estimate,
    largest_remainder,
    norm,
    plan,
    process,
    similar,
)

FILLER = "Nothing else of note is written in this part of the file. " * 30  # keeps each section above the minimum size


def topics(k: int) -> list[tuple[str, int]]:
    """Six facts that belong to section k only (a real document does not repeat its facts in every section)."""
    return [(f"t{k}{chr(97 + i)}x{i} u{k}{chr(100 + i)}y{k}", 10 * (i + 1) + k) for i in range(6)]


def section(k: int, pages: tuple[int, int]) -> list[Piece]:
    facts = " ".join(f"For {t}, the limit is {n} days." for t, n in topics(k))
    return [Piece(f"{facts} {FILLER}", pages[0], pages[1], f"{k}. Part {k}")]


def doc(sections: int = 6) -> dict[str, list[Piece]]:
    return {"rules.pdf": [p for k in range(sections) for p in section(k, (k * 2 + 1, k * 2 + 2))]}


def agree(prompt: str) -> str:
    """A fake comparison of the answer-back with the key (the real one is a model, by meaning): with key facts, each
    must be in the independent answer; with points, any answer agrees."""
    out = []
    for block in prompt.split("\n\n"):
        n = int(block.split(".", 1)[0])
        independent = block.split("INDEPENDENT: ", 1)[1].lower()
        facts = re.search(r"KEY FACTS: (.*)", block)
        ok = all(f.lower() in independent for f in facts.group(1).split("; ")) if facts else bool(independent)
        out.append({"n": n, "agrees": ok})
    return json.dumps(out)


def writer(system: str, prompt: str) -> str:
    """A fake model: writes questions only from facts that are in the text it was given, answers back from it, and
    compares that answer with the key."""
    if "answer KEY" in system:
        return agree(prompt)
    if "NOT STATED" in system:
        text = prompt.split("Questions:")[0]
        out = []
        for line in prompt.split("Questions:\n")[1].splitlines():
            n, q = line.split(". ", 1)
            found = [re.search(rf"For {re.escape(t)}, the limit is (\d+) days", text) for t in re.findall(r"t\d\w+ u\d\w+", q)]
            m = next((x for x in found if x), None)
            gone = "outside business hours" in q  # a question about something the text never states
            out.append({"n": int(n), "answer": f"{m.group(1)} days" if m and not gone else "NOT STATED"})
        return json.dumps(out)
    facts = re.findall(r"For ([a-z0-9 ]+), the limit is (\d+) days\.", prompt)
    k = int(re.search(r"Write (\d+) questions", prompt).group(1))  # type: ignore[union-attr]
    done = prompt.split("Already written")[1].split("Text:")[0] if "Already written" in prompt else ""
    items: list[dict[str, Any]] = []
    for topic, days in facts:
        if len(items) == k:
            break
        if topic in done:
            continue
        quote = f"For {topic}, the limit is {days} days."
        if "EXPLANATION" in system:
            items.append({"question": f"Explain how long the limit for {topic} lasts and why it matters.",
                          "expected": f"{days} days", "rubric": [f"{days} days"], "evidence": [quote]})
        elif "is NOT in it" in system:
            items.append({"question": f"What is the limit for {topic} outside business hours?",
                          "expected": "The text does not say.", "evidence": ""})
        else:
            items.append({"question": f"What is the limit for {topic}?", "expected": f"{days} days",
                          "must_include": [[f"{days} days"]], "evidence": quote})
    return json.dumps(items)


def run(opts: Options, files: dict[str, list[Piece]] | None = None, ask: Any = writer, existing: Any = ()) -> Any:
    return draft_set(ask, build_units(files or doc()), opts, list(existing), workers=1)


def test_units_follow_the_sections_small_neighbours_merge_and_big_ones_split() -> None:
    units = build_units(doc())
    assert [u.label for u in units] == [f"{k}. Part {k}" for k in range(6)]
    tiny = {"a.pdf": [Piece("short", 1, 1, "A"), Piece("also short", 2, 2, "B"), Piece("x" * 3000, 3, 3, "C")]}
    assert len(build_units(tiny)) == 1, "sections under the minimum are merged into their neighbour"
    big = {"b.pdf": [Piece("y" * 4000, 1, 1, "S"), Piece("z" * 4000, 2, 2, "S"), Piece("w" * 4000, 3, 3, "S")]}
    parts = build_units(big)
    assert len(parts) == 2 and sum(len(u.text) for u in parts) >= 12000, "one long section is split, nothing is lost"


def test_every_part_of_the_document_gets_questions_not_a_random_sample() -> None:
    res = run(Options(n=12, complexity="easy", kinds=("facts",), check=False))
    assert len(res.drafted) == 12
    covered = {q["notes"].split("Drafted from: ")[1].split(" (")[0] for q in res.drafted}
    assert covered == {f"{k}. Part {k}" for k in range(6)}, "all six sections are used"
    pages = {tuple(q["pages"]) for q in res.drafted}
    assert all(p and len(p) <= 3 for p in pages), "each question points at the pages its evidence is on"
    assert {q["source"] for q in res.drafted} == {"rules.pdf"}


def test_fewer_questions_than_sections_are_spread_evenly_and_a_repeat_draft_starts_elsewhere() -> None:
    units = build_units(doc(12))
    first, _ = plan(units, Options(n=4, complexity="easy", kinds=("facts",), seed=0))
    again, _ = plan(units, Options(n=4, complexity="easy", kinds=("facts",), seed=1))
    pick = lambda jobs: sorted(units.index(j.units[0]) for j in jobs)  # noqa: E731
    assert pick(first) == [0, 3, 6, 9] and pick(again) == [1, 4, 7, 10] and pick(first) != pick(again)


def test_a_short_text_is_not_asked_for_more_than_it_can_support_and_the_cap_is_fifty() -> None:
    short = [Unit("s.pdf", "S", [Piece("A small text. " * 100, 1, 1, "S")])]
    jobs, notes = plan(short, Options(n=30))
    assert sum(j.k for j in jobs) < 30 and notes and "short" in notes[0]
    many = build_units({"m.pdf": [p for k in range(60) for p in section(k, (k, k))]})
    assert sum(j.k for j in plan(many, Options(n=999))[0]) == MAX_QUESTIONS


def test_kinds_follow_the_choice_and_hard_questions_need_two_distant_parts() -> None:
    units = build_units(doc(8))
    only = plan(units, Options(n=20, kinds=("judge",)))[0]
    assert {j.kind for j in only} == {"judge"}
    mixed = plan(units, Options(n=20, complexity="mixed"))[0]
    counts = Counter(j.kind for j in mixed for _ in range(j.k))
    assert counts["facts"] > counts["judge"] > counts["abstain"] > 0
    assert all(len(j.units) == 1 for j in plan(units, Options(n=20, complexity="easy"))[0])
    hard = plan(units, Options(n=20, complexity="hard", kinds=("facts",)))[0]
    paired = [j for j in hard if len(j.units) == 2]
    assert paired and all(j.k <= 2 and j.units[0] is not j.units[1] for j in paired)
    assert largest_remainder(10, [1, 1, 1]) == [4, 3, 3] and largest_remainder(0, [1]) == [0]


def test_a_question_whose_facts_are_not_in_the_text_word_for_word_is_dropped_and_counted() -> None:
    def liar(system: str, prompt: str) -> str:
        return json.dumps([{"question": "What is the limit for orchid delivery in leap years or any other year?", "expected": "99 days",
                            "must_include": [["99 days"]], "evidence": "orchid delivery 99 days"}])

    res = run(Options(n=2, complexity="easy", kinds=("facts",), check=False), ask=liar)
    assert res.drafted == [] and res.dropped["not found word for word in the text"] >= 1


def test_the_answer_back_check_drops_questions_whose_answer_key_is_wrong_or_missing() -> None:
    def wrong_key(system: str, prompt: str) -> str:
        if "NOT STATED" in system or "answer KEY" in system:
            return writer(system, prompt)
        items = json.loads(writer(system, prompt))
        other = re.findall(r"the limit is (\d+) days", prompt)[-1]  # a number that IS in the text, but for another fact
        items[0]["must_include"] = [[f"{other} days"]]
        return json.dumps(items)

    checked = run(Options(n=6, complexity="easy", kinds=("facts",), check=True), ask=wrong_key)
    assert checked.dropped["answer key did not survive the answer-back check"] >= 1
    unchecked = run(Options(n=6, complexity="easy", kinds=("facts",), check=False), ask=wrong_key)
    assert len(unchecked.drafted) > len(checked.drafted), "without the check a wrong key slips through"


def test_a_not_in_the_document_question_is_dropped_when_the_text_does_answer_it() -> None:
    def answerable(system: str, prompt: str) -> str:
        if "NOT STATED" in system:
            return json.dumps([{"n": n, "answer": "30 days"} for n in range(1, 6)])
        return writer(system, prompt)

    res = run(Options(n=3, complexity="easy", kinds=("abstain",), check=True), ask=answerable)
    assert res.drafted == [] and res.dropped["a 'not in the document' question the files do answer"] >= 1
    ok = run(Options(n=3, complexity="easy", kinds=("abstain",), check=True))
    assert ok.drafted and all(q["kind"] == "abstain" and q["pages"] == [] for q in ok.drafted)


def test_explanations_carry_a_rubric_and_a_quote_that_must_be_in_the_text() -> None:
    res = run(Options(n=3, complexity="mixed", kinds=("judge",), check=True))
    assert res.drafted and all(q["kind"] == "judge" and q["rubric"] for q in res.drafted)
    def fake_quote(system: str, prompt: str) -> str:
        items = json.loads(writer(system, prompt))
        for it in items:
            it["evidence"] = ["a sentence the file never contains"]
        return json.dumps(items)

    bad = run(Options(n=3, kinds=("judge",), check=False), ask=fake_quote)
    assert bad.drafted == [] and bad.dropped["not found word for word in the text"] >= 1


def test_duplicates_and_existing_questions_are_not_drafted_again_and_ids_stay_unique() -> None:
    first = topics(0)[0][0]
    existing = [{"id": "draft-1", "question": f"What is the limit for {first}?"}]
    forgetful = lambda system, prompt: writer(system, prompt.split("Already written")[0] + "Text:" + prompt.split("Text:", 1)[1])  # noqa: E731
    res = run(Options(n=6, complexity="easy", kinds=("facts",), check=False), existing=existing, ask=forgetful)
    assert all(f"for {first}?" not in q["question"] for q in res.drafted)
    ids = [q["id"] for q in res.drafted]
    assert len(set(ids)) == len(ids) and "draft-1" not in ids and res.dropped["duplicate of another question"] >= 1


def test_one_failed_model_call_does_not_lose_the_rest_and_stop_keeps_what_is_done(monkeypatch: Any) -> None:
    from rag.eval import draft

    monkeypatch.setattr(draft, "RETRY_PAUSE", 0.0)
    calls = {"n": 0}

    def flaky(system: str, prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("network down: https://secret.example/key")
        return writer(system, prompt)

    res = run(Options(n=8, complexity="easy", kinds=("facts",), check=False), ask=flaky)
    assert len(res.drafted) == 8 and not res.dropped["the model call failed"]  # tried again, not lost

    def down(system: str, prompt: str) -> str:
        raise RuntimeError("network down: https://secret.example/key")

    res = run(Options(n=8, complexity="easy", kinds=("facts",), check=False), ask=down)
    assert res.dropped["the model call failed"] >= 1
    assert "secret.example" not in " ".join(res.notes), "the message never carries what the error said"
    stopped = draft_set(writer, build_units(doc()), Options(n=12, check=False), [], workers=1, cancelled=lambda: True)
    assert stopped.drafted == []


def test_progress_counts_every_model_call_and_the_estimate_matches_the_plan() -> None:
    steps: list[int] = []
    units = build_units(doc())
    opts = Options(n=6, complexity="easy", kinds=("facts",), check=True)
    jobs, _ = plan(units, opts)
    draft_set(writer, units, opts, [], workers=2, step=lambda: steps.append(1))
    # write, answer back, compare the answer with the key (by meaning): three calls per batch
    assert len(steps) == estimate(jobs, True)["calls"] == 3 * len(jobs)
    assert estimate(jobs, False)["calls"] == len(jobs)
    big = estimate(jobs, True)["tokens"]
    assert big["low"] < big["mid"] < big["high"] and estimate(jobs, False)["tokens"]["mid"] < big["mid"]


def test_the_owners_instructions_and_the_level_reach_the_writer_but_cannot_remove_the_rules() -> None:
    seen: list[str] = []

    def spy(system: str, prompt: str) -> str:
        seen.append(system)
        return "[]"

    run(Options(n=2, complexity="hard", kinds=("facts",), check=False, instructions="Focus on capital rules.\x00"), ask=spy)
    assert seen and "Focus on capital rules." in seen[0] and "Difficulty: hard" in seen[0]
    assert "using ONLY the text" in seen[0] and "unless they would break the rules above" in seen[0]
    assert "\x00" not in seen[0]
    big_text = "x" * 5000
    seen.clear()
    run(Options(n=2, check=False, instructions=big_text), ask=spy)
    assert big_text not in seen[0] and len(seen[0]) < 6000, "the instructions are capped"


def test_norm_and_similar_ignore_formatting() -> None:
    assert norm("**45‑day** | “limit”") == '45-day " limit "'.replace('" limit "', '"limit"') or "45-day" in norm("**45‑day**")
    assert similar("What is the limit for orchid delivery?", "what is the limit for  orchid delivery")
    assert not similar("What is the limit for orchid delivery?", "Who approves the granite supply budget?")
    assert isinstance(Job("facts", 1, []).text, str)


def test_questions_are_asked_in_a_users_words_not_copied_from_the_text() -> None:
    from rag.eval.draft import _RULES, COPIED_RUN, copied_run

    text = "Member states shall ensure that the competent authority publishes the annual report by 30 June each year."
    assert copied_run("When must the competent authority publishes the annual report by 30 June?", text) >= COPIED_RUN
    assert copied_run("By when does the annual report have to come out?", text) < COPIED_RUN
    assert "YOUR OWN words" in _RULES and "never copy a run of more than 5 words" in _RULES

    def copier(system: str, prompt: str) -> str:
        return json.dumps([{"question": "Member states shall ensure that the competent authority publishes what?",
                            "expected": "The annual report.", "must_include": [["annual report"]],
                            "evidence": "the competent authority publishes the annual report"}])

    job = Job("facts", 1, [Unit("f.pdf", "S", [Piece(text, 1, 1, "S")])])
    res = process(copier, job, Options(check=False), [], lambda: None)
    assert res.drafted == [] and res.dropped["copies the document's wording"] == 1


def test_drafts_that_cannot_be_scored_fairly_are_left_out() -> None:
    """From a real run: a 'why' question filed as exact facts with a phrase as its required fact, and a rubric point
    that bundles five facts. Correct answers failed both."""
    from rag.eval.draft import _checkable

    phrase = {"must_include": [["gipsies"], ["ventilator opening into another room", "ventilators which do not ventilate"]]}
    assert _checkable(phrase, "facts") == "a key fact longer than a short fact (an explanation, not an exact fact)"
    assert _checkable({"must_include": [["£750"], ["swamp adder"], ["European Banking Authority"]]}, "facts") == ""
    assert _checkable({"must_include": []}, "facts") == "no short fact to check"
    bundle = {"rubric": ["The theory combined the whistles, the gipsies, the possible motive concerning Helen's marriage, "
                         "Julia's dying allusion to a band, the metallic clang, and the barred windows and doors of the "
                         "old manor house."]}
    assert _checkable(bundle, "judge") == "a rubric point that bundles several facts"
    assert _checkable({"rubric": ["Roylott bends the poker into a curve"]}, "judge") == ""


# ------------------------------------------------------------------------------------------------ from RAGAS
def ragas_units() -> list[Unit]:
    return [Unit("rules.pdf", "1. Returns", [Piece("Customers may return goods within 45 days of delivery. "
                                                   "Refunds are paid to the original card.", 3, 3, "1. Returns")]),
            Unit("rules.pdf", "2. Shipping", [Piece("Shipping is free on orders above 50 euros. Express delivery "
                                                    "costs 9 euros.", 5, 5, "2. Shipping")])]


def ragas_sample(question: str, contexts: list[str], synth: str = "single_hop_specific_query_synthesizer") -> Any:
    return {"question": question, "reference": "…", "contexts": contexts, "synthesizer": synth}


def converter(system: str, prompt: str) -> str:
    """Turns RAGAS's question into our format from the text it is shown; answers back from the text."""
    if "answer KEY" in system:
        return agree(prompt)
    if "NOT STATED" in system:
        return json.dumps([{"n": 1, "answer": "45 days, and free shipping above 50 euros"}])
    assert "Do not change the question" in system
    if "colour" in prompt:
        return json.dumps({"kind": "none"})
    if "warranty" in prompt:  # a fact the text does not hold: the grounding check must drop it
        return json.dumps({"kind": "facts", "expected": "2 years", "must_include": [["2 years"]],
                           "evidence": ["2 years"]})
    if "Shipping is free" in prompt:
        return json.dumps({"kind": "judge", "expected": "45 days; shipping free above 50 euros.",
                           "rubric": ["45 days to return", "free shipping above 50 euros"], "mistakes": ["30 days"],
                           "evidence": ["within 45 days of delivery", "free on orders above 50 euros"]})
    return json.dumps({"kind": "facts", "expected": "45 days.", "must_include": [["45 days"]],
                       "evidence": ["within 45 days of delivery"]})


def test_ragas_questions_are_turned_into_ours_and_pass_our_checks() -> None:
    from rag.eval.draft import from_ragas

    units = ragas_units()
    a, b = units[0].pieces[0].text, units[1].pieces[0].text
    samples = [ragas_sample("How long do I have to send something back after it arrives?", [a]),
               ragas_sample("If I return an order, how long do I have, and when is delivery free of charge?",
                            [f"<1-hop>\n\n{a}", f"<2-hop>\n\n{b}"],
                            "multi_hop_specific_query_synthesizer"),
               ragas_sample("What colour are the delivery boxes in the shop?", [a]),
               ragas_sample("How long is the warranty on goods I buy here?", [a]),
               ragas_sample("Where is the head office located these days?", ["text that is in no chosen file"])]
    calls = Counter[str]()
    res = from_ragas(converter, samples, units, Options(n=5, check=True), [], step=lambda: calls.update(["x"]))
    got = {q["question"]: q for q in res.drafted}
    assert len(got) == 2
    single = got[samples[0]["question"]]
    assert single["group"] == "ragas-single-hop" and single["kind"] == "facts" and single["pages"] == [3]
    assert single["status"] == "pending" and single["id"].startswith("ragas-") and "Drafted by RAGAS" in single["notes"]
    multi = got[samples[1]["question"]]
    assert multi["group"] == "ragas-multi-hop" and multi["kind"] == "judge" and len(multi["rubric"]) == 2
    assert res.dropped == Counter({"no clear answer in its passages": 1, "not found word for word in the text": 1,
                                   "its passages were not found in the chosen files": 1})
    assert any("1 of the 2 kept need more than one passage" in n for n in res.notes)
    assert calls["x"] == len(samples), "every sample moves the bar, also the one whose passages are not found (Q11)"


def test_ragas_questions_failing_the_answer_back_or_over_the_count_are_left_out() -> None:
    from rag.eval.draft import from_ragas

    units = ragas_units()
    a = units[0].pieces[0].text

    def wrong_back(system: str, prompt: str) -> str:
        return json.dumps([{"n": 1, "answer": "NOT STATED"}]) if "NOT STATED" in system else converter(system, prompt)
    res = from_ragas(wrong_back, [ragas_sample("How long do I have to send something back after it arrives?", [a])],
                     units, Options(n=5, check=True), [])
    assert not res.drafted and res.dropped["answer key did not survive the answer-back check"] == 1
    many = [ragas_sample(f"How long do I have to send item number {i} back after it arrives home?", [a])
            for i in range(3)]
    capped = from_ragas(converter, many, units, Options(n=1, check=False), [])
    assert len(capped.drafted) == 1 and capped.dropped["more than asked for"] + capped.dropped[
        "duplicate of another question"] == 2


def test_the_answer_back_compares_by_meaning_so_other_words_survive_and_a_wrong_key_does_not() -> None:
    """Until 2026-12-12 the key's facts had to appear word for word in the answer-back: "credit-insurance" against a
    key of "credit insurance" dropped a good question. Now one call compares them by meaning."""
    from rag.eval.draft import _AGREE, _CHECK, UNCLEAR, agreement, survives

    item = {"question": "What does the budget ban?", "expected": "Credit insurance charges on payday loans.",
            "must_include": [["credit insurance"]]}
    seen: list[str] = []

    def judge(system: str, prompt: str) -> str:
        seen.append(prompt)
        return json.dumps([{"n": 1, "agrees": True}, {"n": 2, "agrees": False}])

    got = agreement(judge, "facts", [(1, item, "It bans credit-insurance charges."), (2, item, "It bans late fees.")])
    assert got == {1: True, 2: False} and seen and "KEY FACTS: credit insurance" in seen[0]
    assert "by meaning, never by wording" in _AGREE and "hyphens" in _AGREE
    answers = {1: "It bans credit-insurance charges.", 2: "It bans late fees.", 3: "NOT STATED"}
    assert survives("facts", 1, answers, got) == ""
    assert survives("facts", 2, answers, got) == "answer key did not survive the answer-back check"
    assert survives("facts", 3, answers, got) == "answer key did not survive the answer-back check"
    assert survives("facts", 4, answers, got) == "answer key did not survive the answer-back check"
    assert survives("facts", 1, answers, None) == "", "an unreadable comparison keeps the question, unchecked"
    assert survives("abstain", 3, answers, {}) == "" and survives("abstain", 1, answers, {}) != ""
    assert agreement(lambda s, p: "no json here", "facts", [(1, item, "x")]) is None
    # a question with two readings has no single right answer: dropped, whatever its kind, and never compared
    two = {5: "UNCLEAR: the 2023 figure or the 2024 figure"}
    assert survives("facts", 5, two, {5: True}) == UNCLEAR and survives("abstain", 5, two, {}) == UNCLEAR
    assert "UNCLEAR" in _CHECK and "more than one way" in _CHECK


def test_a_number_is_matched_whole_and_questions_that_differ_in_a_number_are_not_duplicates() -> None:
    from rag.eval.draft import contains
    from rag.eval.questions import _quotes

    assert contains("Refunds take 45 days.", "45 days") and not contains("Refunds take 45 days.", "5 days")
    assert not contains("Founded in 2012.", "12") and not contains("It costs 12.5 dollars.", "12")
    assert contains("It costs 12.5 dollars.", "12.5") and contains("The total is $1,859 for the year.", "$1,859")
    assert not similar("How many orders were placed in 2023?", "How many orders were placed in 2024?")
    assert similar("How many orders were placed in 2023?", "how many orders were placed in  2023?")
    assert _quotes(["a quote", None]) == ("a quote",)



def test_drafting_slots_cover_the_start_of_a_file_and_never_pile_on_the_last_passage() -> None:
    """Q3: with fewer questions than passages, the slots are even steps from the file's start."""
    from rag.eval import draft

    units = [draft.Unit("f.md", f"S{i}", [draft.Piece(f"Passage {i} " + "word " * 200, 1, 1, f"S{i}")])
             for i in range(20)]
    seen: set[int] = set()
    for seed in range(8):
        jobs, _ = draft.plan(units, draft.Options(n=5, seed=seed, complexity="easy", kinds=("facts",), check=False))
        idx = sorted(units.index(j.units[0]) for j in jobs for _ in range(j.k))
        assert len(idx) == 5
        seen.update(idx)
        assert idx.count(19) <= 1, f"seed {seed}: the last passage is picked more than once {idx}"
    assert 0 in seen and 1 in seen, "the first passages of a file can be drafted from"


def test_a_draft_kept_because_its_check_could_not_be_read_is_not_labelled_checked() -> None:
    """Q1: the note says what happened to the question, not what was asked for."""
    from rag.eval.draft import _CHECK, finalize

    text = "The delivery limit for orchids is 45 days from the order date, as the supply rules say."
    question = {"question": "How long can an orchid delivery take?", "expected": "45 days.",
                "must_include": [["45 days"]], "evidence": "The delivery limit for orchids is 45 days"}

    def run(check_reply: str) -> str:
        def ask(system: str, prompt: str) -> str:
            return check_reply if system == _CHECK else json.dumps([question])

        job = Job("facts", 1, [Unit("f.pdf", "S", [Piece(text, 1, 1, "S")])])
        res = process(ask, job, Options(check=True), [], lambda: None)
        assert len(res.drafted) == 1, res.dropped
        d = res.drafted[0]
        q = finalize(d["raw"], d["kind"], d["job"], "q1", Options(check=True))
        assert q is not None
        return str(q["notes"])

    assert "not double-checked (the check could not be read)" in run("this is not a list")
    assert "answer-back checked" not in run("this is not a list")


def test_a_drafts_stored_quotes_are_in_the_text_and_its_pages_cover_every_quote() -> None:
    """Q4: a reworded quote is not stored (the evidence trace would call the evidence lost). Q5: a one-file answer
    with two quotes keeps both quotes' pages, so citing the second quote's page is not a wrong page."""
    from rag.eval.draft import finalize

    p1 = Piece("The delivery limit for orchids is 45 days from the order date. " + FILLER, 3, 3, "A")
    p2 = Piece("Late orchid deliveries are refunded within 10 days of the claim. " + FILLER, 9, 9, "B")
    job = Job("facts", 1, [Unit("rules.pdf", "A", [p1]), Unit("rules.pdf", "B", [p2])])
    raw = {"question": "How long can an orchid delivery take, and how fast is a late one refunded?",
           "expected": "45 days; refunded within 10 days.", "must_include": [["45 days"], ["10 days"]],
           "evidence": ["The delivery limit for orchids is 45 days",
                        "Late orchid deliveries are refunded within 10 days",
                        "orchids may take up to forty-five days"]}  # the last one is reworded: not in the text
    q = finalize(raw, "facts", job, "q1", Options(check=False))
    assert q is not None
    assert q["evidence"] == ["The delivery limit for orchids is 45 days",
                             "Late orchid deliveries are refunded within 10 days"]
    assert q["source"] == "rules.pdf" and 3 in q["pages"] and 9 in q["pages"]


def test_a_reply_is_read_after_the_thinking_even_when_the_server_dropped_its_opening_tag() -> None:
    """Q10: the writers' reader removed thinking its own way; a list written while thinking was read as the reply."""
    from rag.eval.draft import parse_json_list

    reply = 'Let me draft: [{"question": "draft one"}]</think>[{"question": "final one"}]'
    assert parse_json_list(reply) == [{"question": "final one"}]
    assert parse_json_list('<think>[{"question": "thinking"}]</think>\n[{"question": "final"}]') == [
        {"question": "final"}]
    with pytest.raises(ValueError):
        parse_json_list('<think>[{"question": "cut off while thinking"}]')


def test_a_ragas_question_whose_check_reply_cannot_be_read_is_kept_and_labelled_as_in_our_writers() -> None:
    """Q12: our two writers kept such a question, labelled not double-checked; the RAGAS path dropped it."""
    from rag.eval.draft import from_ragas

    units = ragas_units()
    a = units[0].pieces[0].text

    def unreadable_back(system: str, prompt: str) -> str:
        return "Sorry, I cannot help with that." if "NOT STATED" in system else converter(system, prompt)
    res = from_ragas(unreadable_back, [ragas_sample("How long do I have to send something back after it arrives?",
                                                    [a])], units, Options(n=5, check=True), [])
    assert len(res.drafted) == 1 and "not double-checked (the check could not be read)" in res.drafted[0]["notes"]
    checked = from_ragas(converter, [ragas_sample("How long do I have to send something back after it arrives?", [a])],
                         units, Options(n=5, check=True), [])
    assert "answer-back checked" in checked.drafted[0]["notes"]
