# ADR-0002: Fall back to a second payment provider on timeout only

- **Status:** Accepted (v2.0)
- **Date:** 2025-03-20
- **Deciders:** Priya Raghunathan, Kenji Watanabe

## Context

INC-2025-031 showed that a single provider is a single point of failure: a DNS failure at Payflow
delayed 2,310 orders for 47 minutes.

## Decision

Add BackupPay as a secondary provider. The router falls back **only on timeouts**. A card decline
is never retried elsewhere, because repeated attempts on different providers look like card testing
to issuers and can harm authorisation rates. Refunds go back through the provider that took the
charge.

## Alternatives considered

- Active-active split by tenant: rejected, uneven fees and harder reconciliation.
- Retry the same provider only: does not help when the provider is down.

## Consequences

Two integrations to maintain and reconcile. Fallback rates are monitored; sustained fallback
triggers a SEV2 review.
