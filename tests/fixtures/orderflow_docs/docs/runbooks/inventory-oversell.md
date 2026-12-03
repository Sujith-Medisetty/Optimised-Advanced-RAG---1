# Runbook: Inventory over-selling

**Severity:** SEV2. **Owner:** Inventory team (lead: Aisha Rahman).

## Symptoms

- Customers report orders confirmed for items that later cannot be shipped.
- `available` stock negative or `reserved` greater than `on_hand` for a SKU.
- Alert: `stock_invariant_violation`.

## Background

Over-selling happened during the Larkspur Foods flash sale (INC-2025-077, 2025-11-02) because two
concurrent checkouts both read the same `available` figure. The fix, released as v2.2.1, locks the
stock row (`SELECT ... FOR UPDATE`) during the reservation. If you see over-selling on v2.2.1 or
later, treat it as a new bug.

Remember how reservations work: a reservation holds stock for **10 minutes** by default. If the
order is not paid in that time, the `release_expired_reservations` job (every minute) frees the
stock. Tenants can change the TTL within 5-60 minutes.

## Triage

1. Identify the SKU and tenant. Query `stock` for `on_hand`, `reserved`.
2. Compare `reserved` with the sum of active reservations:
   `SELECT SUM(quantity) FROM reservations WHERE sku=:sku AND NOT committed AND NOT released`.
3. Check whether `release_expired_reservations` is running (beat logs).

## Mitigation

- If the beat scheduler is down, restart it; expired reservations will be released on the next run.
- If `reserved` drifted from the real total, correct it in a transaction with a second engineer
  reviewing (four-eyes rule) and record the change in the audit log.
- Contact affected customers via Support (lead: Ellen Brandt); offer a refund or backorder.

## Prevention

Confirm the deployed version is at least v2.2.1 and that the row-level locking test passes in
staging. Load-test flash-sale traffic before large tenant events.
