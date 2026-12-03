"""Create a small synthetic pilot corpus (docs + python repo + data + excluded media + duplicates).
Only writes under the target dir you pass. Default: ~/Downloads/rag-pilot-data."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REFUND_MD = """# Refund Policy

## Eligibility
Orders can be refunded within 30 days of delivery. Call `validate_refund(order)` to check.

## Processing
Refunds are processed within 5 business days.

```python
from payments import validate_refund
validate_refund(order_id="A-1001")
```

## Eligibility
Orders can be refunded within 30 days of delivery. Call `validate_refund(order)` to check.
"""  # note: duplicated section on purpose, to exercise duplicate handling

PAYMENTS_PY = '''"""Payments module."""
from datetime import datetime, timedelta


class RefundError(Exception):
    """Raised when a refund is not allowed."""


def validate_refund(order: dict) -> bool:
    """Return True if the order is within the 30 day refund window."""
    delivered = order["delivered_at"]
    if datetime.utcnow() - delivered > timedelta(days=30):
        raise RefundError("window expired")
    return True


def retry_payment(payment_id: str, attempts: int = 3) -> bool:
    """Retry a failed payment with backoff."""
    for _ in range(attempts):
        pass
    return False
'''

TEST_PY = '''from payments import validate_refund


def test_validate_refund_ok():
    assert validate_refund({"delivered_at": __import__("datetime").datetime.utcnow()})
'''


def main(target: Path) -> None:
    (target / "docs").mkdir(parents=True, exist_ok=True)
    (target / "docs" / "refund-policy.md").write_text(REFUND_MD)
    (target / "docs" / "refund-policy-copy.md").write_text(REFUND_MD)  # exact duplicate file
    (target / "docs" / "notes.txt").write_text("Retry failed payments up to 3 times.\n" * 40)
    (target / "data").mkdir(exist_ok=True)
    (target / "data" / "refunds.csv").write_text("order,amount\n" + "A-1,10\n" * 200)
    (target / "media").mkdir(exist_ok=True)
    (target / "media" / "diagram.png").write_bytes(b"\x89PNG\r\n" + b"0" * 2048)
    repo = target / "repos" / "payments-service"
    (repo / "src").mkdir(parents=True, exist_ok=True)
    (repo / "tests").mkdir(exist_ok=True)
    (repo / "src" / "payments.py").write_text(PAYMENTS_PY)
    (repo / "tests" / "test_payments.py").write_text(TEST_PY)
    (repo / "pyproject.toml").write_text('[project]\nname = "payments-service"\n')
    (repo / ".venv" / "lib").mkdir(parents=True, exist_ok=True)
    (repo / ".venv" / "lib" / "ignored.py").write_text("x = 1\n")
    if not (repo / ".git").exists():
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
    print(f"Sample corpus written to {target}")


if __name__ == "__main__":
    default = Path.home() / "Downloads" / "rag-pilot-data"
    dest = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else default
    main(dest)
