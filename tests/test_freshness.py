"""An earlier answer must not be trusted as current when the files it cited have changed."""

from __future__ import annotations

from typing import Any

from rag.api.freshness import changed_files, stale_note
from stack import make_stack
from test_api import POLICY, Scripted, ToolCall, as_user, calls, events, replace, says, upload

V1 = "# Policy\n\nRefunds close after 45 days of delivery.\n\n# Shipping\n\nParcels leave within two working days.\n"
V2 = V1.replace("45 days", "30 days")


def msg(mid: int, ids: list[str], path: str = "docs/policy.md") -> dict[str, Any]:
    return {"id": mid, "role": "assistant", "sources": [{"chunk_id": c, "path": path} for c in ids]}


def test_only_the_passages_whose_words_changed_are_reported() -> None:
    s = make_stack("memory")
    s.ingest(V1)
    before = {c.section_path[0]: c.chunk_id for c in s.manifest.chunks("d1")}
    s.ingest(V2)  # one passage changed, one did not
    answer = msg(7, list(before.values()))
    assert changed_files(s.raw_index, [answer]) == {7: ["docs/policy.md"]}
    only_shipping = msg(8, [before["Shipping"]])
    assert changed_files(s.raw_index, [only_shipping]) == {}, "an untouched passage is still what the answer read"


def test_a_removed_file_counts_as_changed_and_other_messages_are_ignored() -> None:
    s = make_stack("memory")
    s.ingest(V1)
    ids = [c.chunk_id for c in s.manifest.chunks("d1")]
    s.raw_index.delete(ids)
    msgs = [msg(1, ids), {"id": 2, "role": "user", "text": "hi"}, {"id": 3, "role": "assistant", "sources": []}]
    assert changed_files(s.raw_index, msgs) == {1: ["docs/policy.md"]}


def test_the_check_never_breaks_a_chat() -> None:
    class Broken:
        def get(self, ids: Any) -> Any:
            raise RuntimeError("index down")

    assert changed_files(Broken(), [msg(1, ["x"])]) == {}
    assert changed_files(Broken(), []) == {}


def test_the_note_names_the_files_and_tells_the_model_to_search_again() -> None:
    assert stale_note({}) == ""
    note = stale_note({1: ["a.md"], 2: ["a.md", "b.md"]})
    assert "a.md, b.md" in note and "Search again" in note and "out of date" in note
    many = stale_note({1: [f"f{i}.md" for i in range(9)]})
    assert "and 3 more" in many


def test_in_the_app_a_replaced_file_labels_the_old_answer_and_warns_the_model_on_the_next_turn(stack: Any) -> None:
    _, ctx = stack
    admin = as_user(stack, "admin")
    doc = upload(admin, ctx, "refunds.md", POLICY, "company")
    fake = Scripted([calls(ToolCall("t1", "search_docs", {"query": "refund physical goods"})), says("45 days [1]."),
                     says("Let me check again: 30 days.")])
    ctx.agent.llm = fake
    alice = as_user(stack, "alice")
    cid = events(alice.post("/api/chat", json={"message": "Physical refunds?"}))[0]["id"]
    fresh = alice.get(f"/api/conversations/{cid}").json()["messages"][1]
    assert "changed_files" not in fresh, "nothing changed yet: no label"
    assert replace(admin, ctx, doc["id"], "refunds.md", POLICY.replace("45 days", "30 days")).status_code == 202
    old = alice.get(f"/api/conversations/{cid}").json()["messages"][1]
    assert len(old["changed_files"]) == 1 and old["changed_files"][0].endswith("refunds.md")
    events(alice.post("/api/chat", json={"message": "So can I still return on day 40?", "conversation_id": cid}))
    last_question = fake.seen[-1][-1]["content"]
    text = last_question if isinstance(last_question, str) else str(last_question)
    assert "have changed or been removed since" in text and "refunds.md" in text
