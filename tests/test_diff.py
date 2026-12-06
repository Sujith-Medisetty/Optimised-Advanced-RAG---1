from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from helpers import scale
from rag.ingest.diff import DiffPolicy, TooDifferent, myers_diff, plan_update


def lcs_len(a: list[str], b: list[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) - 1, -1, -1):
        for j in range(len(b) - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    return dp[0][0]


def apply_ops(old: list[str], new: list[str], ops: list[tuple[str, int, int]]) -> list[str]:
    out: list[str] = []
    for kind, i, j in ops:
        if kind == "keep":
            assert old[i] == new[j]
            out.append(old[i])
        elif kind == "add":
            out.append(new[j])
    return out


small_lists = st.lists(st.sampled_from(list("abcd")), max_size=14)


@settings(max_examples=scale(400), deadline=None)
@given(small_lists, small_lists)
def test_myers_is_minimal_and_reconstructs(old: list[str], new: list[str]) -> None:
    ops = myers_diff(old, new)
    edits = sum(1 for k, _, _ in ops if k != "keep")
    assert edits == len(old) + len(new) - 2 * lcs_len(old, new)  # the shortest possible edit script
    assert apply_ops(old, new, ops) == new
    keeps = [(i, j) for k, i, j in ops if k == "keep"]
    assert keeps == sorted(keeps) and len({i for i, _ in keeps}) == len(keeps)
    assert sorted(i for k, i, _ in ops if k != "add") == list(range(len(old)))  # every old item once
    assert sorted(j for k, _, j in ops if k != "remove") == list(range(len(new)))  # every new item once


def test_identical_lists_have_no_changes() -> None:
    plan = plan_update(["a", "b", "c"], ["a", "b", "c"])
    assert plan.add == () and plan.remove == () and len(plan.keep) == 3 and not plan.full_reindex


def test_insert_in_middle_is_one_add() -> None:
    plan = plan_update(["a", "b", "c", "d"], ["a", "b", "X", "c", "d"])
    assert plan.add == (2,) and plan.remove == ()
    assert plan.keep == ((0, 0), (1, 1), (2, 3), (3, 4))


def test_duplicates_are_ordinary_entries() -> None:
    # three identical paragraphs; the middle one is edited
    plan = plan_update(["P", "P", "P", "z"], ["P", "Q", "P", "z"])
    assert len(plan.add) == 1 and len(plan.remove) == 1 and len(plan.keep) == 3


def test_deleting_one_of_identical_copies_removes_the_last_one() -> None:
    plan = plan_update(["P", "P", "P", "z"], ["P", "P", "z"])
    assert plan.remove == (2,) and plan.add == ()  # earliest copies are matched first


def test_adding_an_identical_copy_adds_after_the_matched_ones() -> None:
    plan = plan_update(["P", "z"], ["P", "P", "z"])
    assert plan.add == (1,) and plan.remove == ()


def test_moved_chunk_is_a_remove_plus_add() -> None:
    plan = plan_update(["a", "b", "c", "d", "e"], ["a", "c", "d", "e", "b"])
    assert len(plan.add) == 1 and len(plan.remove) == 1


def test_first_ingest_is_all_adds_not_a_full_reindex() -> None:
    plan = plan_update([], ["a", "b"])
    assert plan.add == (0, 1) and not plan.full_reindex and plan.reason == "first ingest"


def test_by_default_unchanged_chunks_are_kept_however_much_changed() -> None:
    plan = plan_update(["a", "b", "c", "d"], ["a", "X", "Y", "Z"])
    assert not plan.full_reindex and plan.keep == ((0, 0),)


def test_safety_valve_when_enabled_and_most_of_the_document_changed() -> None:
    old = [f"o{i}" for i in range(10)]
    new = [f"n{i}" for i in range(10)]
    plan = plan_update(old, new, DiffPolicy(max_changed_ratio=0.5))
    assert plan.full_reindex and plan.keep == () and len(plan.add) == 10 and len(plan.remove) == 10


def test_safety_valve_threshold_is_configurable() -> None:
    old = ["a", "b", "c", "d"]
    new = ["a", "b", "X", "Y"]
    assert plan_update(old, new, DiffPolicy(max_changed_ratio=0.9)).full_reindex is False
    assert plan_update(old, new, DiffPolicy(max_changed_ratio=0.3)).full_reindex is True


def test_huge_edit_distance_falls_back_instead_of_exploding() -> None:
    old = [f"o{i}" for i in range(400)]
    new = [f"n{i}" for i in range(400)]
    plan = plan_update(old, new, DiffPolicy(max_edit_distance=50, max_changed_ratio=1.0))
    assert plan.full_reindex and "too large" in plan.reason
    try:
        myers_diff(old, new, max_edit_distance=50)
    except TooDifferent:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected TooDifferent")


def test_large_mostly_equal_lists_are_fast() -> None:
    old = [f"h{i}" for i in range(20000)]
    new = old[:10000] + ["inserted"] + old[10000:]
    plan = plan_update(old, new)
    assert plan.add == (10000,) and plan.remove == () and len(plan.keep) == 20000
