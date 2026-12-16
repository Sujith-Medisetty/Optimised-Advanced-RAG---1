"""Card, national ID and bank numbers never reach the assistant (to-do 29, decided 2026-12-14): masked in what a
lookup returns, so no answer, source card or model provider sees them; names, emails and phones stay visible."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

from rag.api.agent import Agent, AgentConfig, Refs
from rag.security.personal import mask, mask_text
from rag.tools import Tools
from test_api import Scripted, as_user, says, upload

CARD, IBAN, SSN = "4111 1111 1111 1111", "GB82 WEST 1234 5698 7654 32", "123-45-6789"
RECORD = (f"# Customer record\n\nJane Roe, jane.roe@example.com, phone +1 416 555 0199. Card on file: {CARD}. "
          f"Refunds go to IBAN {IBAN}. Social security number {SSN}. Account number: 12345678. "
          "Her 2027-28 credit limit is 1,410 dollars, order ORD-014965523.\n")


@pytest.mark.parametrize(("text", "masked", "kinds"), [
    ("4111 1111 1111 1111, 4111-1111-1111-1111, 4111111111111111", "•••• 1111, •••• 1111, •••• 1111", {"card": 3}),
    ("Amex 3782 822463 10005", "Amex •••• 0005", {"card": 1}),
    ("SSN 123-45-6789; SIN 130 692 544; NINO AB 12 34 56 C", "SSN •••• 6789; SIN •••• 2544; NINO •••• 456C",
     {"national ID": 3}),
    ("IBAN GB82 WEST 1234 5698 7654 32 or DE89370400440532013000", "IBAN •••• 5432 or •••• 3000", {"bank account": 2}),
    ("Account number: 12345678 and acct #0012-3456-78", "Account number: •••• 5678 and acct #•••• 5678",
     {"bank account": 2}),
    ("My account number is 12345678; the old account was 87654321", "My account number is •••• 5678; the old "
     "account was •••• 4321", {"bank account": 2}),
])
def test_each_kind_is_masked_to_its_last_four_characters(text: str, masked: str, kinds: dict[str, int]) -> None:
    found: Counter[str] = Counter()
    assert mask_text(text, found) == masked and dict(found) == kinds


@pytest.mark.parametrize("text", [
    "4111 1111 1111 1112",  # fails the card check digit
    "000-12-3456 and 666-12-3456",  # social security ranges never issued
    "GB00 WEST 1234 5698 7654 32",  # fails the IBAN check
    "Phone +1 416 555 0199, order ORD-014965523, customer C00100000, sort code 12-34-56",
    "| 215 | 369 | 374 | 451 | 1,410 |, the 2027-28 2028-29 budget, ISBN 978-0-306-40615-7, 2026-12-14, 0.1454",
    "jane.roe@example.com, Jane Roe",  # names and emails stay: people need them at work
])
def test_ordinary_figures_names_and_emails_are_left_alone(text: str) -> None:
    assert mask_text(text) == text


def test_a_table_result_is_masked_too_even_a_card_number_stored_as_a_number() -> None:
    found: Counter[str] = Counter()
    rows = {"columns": ["card", "n"], "rows": [[4111111111111111, 3], ["4111 1111 1111 1111", 12345678901234]]}
    assert mask(rows, found) == {"columns": ["card", "n"], "rows": [["•••• 1111", 3], ["•••• 1111", 12345678901234]]}
    assert found == {"card": 2}


def run(stack: Any, mask_ids: bool) -> tuple[list[dict[str, Any]], Scripted]:
    _, ctx = stack
    alice = as_user(stack, "alice")
    upload(alice, ctx, "customer.md", RECORD)
    tools = Tools(ctx.rag, (), viewer=alice.get("/api/me").json()["user"]["id"])
    model = Scripted([says("Jane's card ends in 1111. [1]")])
    out = list(Agent(model, AgentConfig(first_search=True, mask_ids=mask_ids)).run(
        "What card and bank details does Jane Roe have on file?", [], tools, Refs()))
    return out, model


def test_the_model_and_the_source_cards_never_get_the_full_numbers(stack: Any) -> None:
    out, model = run(stack, mask_ids=True)
    sent = str(model.seen[0])
    for full in (CARD, IBAN, SSN, "12345678"):
        assert full not in sent, f"{full} reached the model"
    assert "•••• 1111" in sent and "•••• 5432" in sent and "•••• 6789" in sent and "•••• 5678" in sent
    assert "never guess them" in sent, "the model is told the numbers are hidden on purpose"
    assert "jane.roe@example.com" in sent and "+1 416 555 0199" in sent and "1,410" in sent and "ORD-014965523" in sent
    final = next(e for e in out if e["type"] == "final")
    assert final["sources"] and CARD not in str(final["sources"]) and "•••• 1111" in str(final["sources"])


def test_turned_off_the_assistant_sees_the_numbers_as_written(stack: Any) -> None:
    _, model = run(stack, mask_ids=False)
    assert CARD in str(model.seen[0]) and "never guess them" not in str(model.seen[0])


def test_the_setting_is_on_by_default(stack: Any) -> None:
    """Saving it on the web and reaching the chat is checked with every setting in test_settings_apply.py."""
    _, ctx = stack
    assert ctx.agent.cfg.mask_ids is True
