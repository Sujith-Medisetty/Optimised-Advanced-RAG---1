# ADR-0001: Store money as integer minor units

- **Status:** Accepted (applied to the whole API in v2.0)
- **Date:** 2025-04-10
- **Deciders:** Priya Raghunathan, Tomasz Wieczorek

## Context

v1 passed amounts as decimal strings. Clients parsed them with floating point, producing off-by-a-penny
errors (for example 0.1 + 0.2). Currencies also differ in exponent: JPY has none, KWD has three.

## Decision

Represent every amount as an **integer number of minor units** plus an ISO 4217 currency code.
Tax lines use banker's rounding (round-half-even). Never use `float` for money; the `Money` class
rejects non-integers.

## Consequences

- Breaking change for API clients; shipped in v2.0 with the `/v2` prefix.
- Arithmetic is exact and cheap; formatting is the only place a decimal appears.
- We store `BIGINT` columns, which fit any realistic order value.
