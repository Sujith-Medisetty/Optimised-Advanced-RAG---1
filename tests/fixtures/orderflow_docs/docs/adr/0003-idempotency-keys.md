# ADR-0003: Idempotency keys with a 24 hour retention

- **Status:** Accepted (required on mutating endpoints since v1.3)
- **Date:** 2025-01-30
- **Deciders:** Daniel Okafor, Tomasz Wieczorek

## Context

Network retries caused duplicate orders and charges. Clients could not tell whether a timed-out
request had succeeded.

## Decision

`POST /orders` and `POST /refunds` require an `Idempotency-Key` header. We store the response keyed
by the header and a hash of the request. A repeat with the same key and body returns the stored
response; the same key with a different body is rejected. Keys are retained for **24 hours**.

## Consequences

- Safe client retries.
- INC-2025-058 (2025-08-14) showed the danger of a misconfigured retention window: a cache TTL of
  1 hour instead of 24 let late retries create 112 duplicate charges. We added a configuration
  guard and a regression test.
