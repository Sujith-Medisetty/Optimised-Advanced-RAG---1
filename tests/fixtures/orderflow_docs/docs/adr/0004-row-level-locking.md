# ADR-0004: Row-level locking for stock reservations

- **Status:** Accepted (v2.2.1)
- **Date:** 2025-11-10
- **Deciders:** Aisha Rahman, Kenji Watanabe

## Context

INC-2025-077: during the Larkspur Foods flash sale, concurrent checkouts both read the same
available quantity and both reserved it, over-selling inventory.

## Decision

Lock the stock row with `SELECT ... FOR UPDATE` inside the reservation transaction, so reservations
for one SKU are serialised. Optimistic versioning was considered but caused retry storms under
flash-sale contention.

## Consequences

- Correctness under concurrency; a single hot SKU is now a serialisation point (acceptable at our
  observed peak of about 400 reservations per second per SKU).
- The release job takes the same lock, so expiry and reservation cannot interleave.
