"""Create a small synthetic pilot corpus (docs + data + excluded media + duplicates).
Only writes under the target dir you pass. Default: ~/Downloads/rag-pilot-data."""

from __future__ import annotations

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




def main(target: Path) -> None:
    (target / "docs").mkdir(parents=True, exist_ok=True)
    (target / "docs" / "refund-policy.md").write_text(REFUND_MD)
    (target / "docs" / "refund-policy-copy.md").write_text(REFUND_MD)  # exact duplicate file
    (target / "docs" / "notes.txt").write_text("Retry failed payments up to 3 times.\n" * 40)
    (target / "data").mkdir(exist_ok=True)
    (target / "data" / "refunds.csv").write_text("order,amount\n" + "A-1,10\n" * 200)
    (target / "media").mkdir(exist_ok=True)
    (target / "media" / "diagram.png").write_bytes(b"\x89PNG\r\n" + b"0" * 2048)
    print(f"Sample corpus written to {target}")


if __name__ == "__main__":
    default = Path.home() / "Downloads" / "rag-pilot-data"
    dest = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else default
    main(dest)
