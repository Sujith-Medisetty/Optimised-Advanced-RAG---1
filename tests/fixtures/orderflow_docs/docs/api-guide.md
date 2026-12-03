# OrderFlow API Guide (v2)

Base URL: `https://api.orderflow.example/v2`. This guide covers API version **v2** (releases
2.0 and later). The `/v1` API is deprecated and will be shut down on **2026-06-30**.

## Authentication

Send your API key as a bearer token: `Authorization: Bearer of_live_...`. Keys starting with
`of_test_` hit the sandbox. Enterprise customers can instead use OAuth2 client credentials
(added in v2.2).

## Rate limits

Limits apply per API key and per minute: **Starter 60**, **Growth 300**, **Enterprise 1,200**
requests. When exceeded you receive HTTP 429 with error `ERR_5001` and a `Retry-After` header.

## Idempotency

`POST /orders` and `POST /orders/{id}/refunds` **require** an `Idempotency-Key` header
(error `ERR_1002` if missing). Replaying the same key with the same body returns the original
response. Reusing a key with a different body is rejected. Keys are kept for 24 hours.

## Money

All amounts are **integers in minor units** (pence, cents). `1050` with currency `GBP` is
GBP 10.50. Decimal strings (accepted in v1) are rejected in v2.

## Orders

| Method | Path | Description |
|---|---|---|
| POST | `/orders` | Create an order (1-200 line items) |
| GET | `/orders/{id}` | Fetch an order |
| GET | `/orders?cursor=&limit=` | List orders, cursor-paginated (v2.2) |
| POST | `/orders/{id}/pay` | Charge the order with a payment token |
| POST | `/orders/{id}/cancel` | Cancel (only before fulfilment starts) |
| POST | `/orders/{id}/refunds` | Full or partial refund |

Orders above 25,000 GBP-equivalent are flagged `needs_manual_review`.

### Order statuses

`created`, `awaiting_payment`, `paid`, `fulfilling`, `shipped`, `delivered`, `cancelled`,
`refund_pending`, `refunded`, `payment_failed`. `cancelled` and `refunded` are terminal. An order
unpaid for 30 minutes is cancelled automatically.

## Refunds

Refund windows:

- **Physical goods:** 45 days from delivery.
- **Digital goods:** 14 days from purchase.
- **Perishable goods:** not refundable, except for damage reported within 48 hours of delivery.

Partial refunds are supported (v2.1): send an `amount_minor` below the refundable total; the
order stays `delivered` and a refund record is appended.

## Inventory

`POST /inventory/reservations` reserves stock for an order. The default reservation lifetime is
**15 minutes**; set `ttl_minutes` between 5 and 60. If the order is not paid in time the
reservation is released automatically and a later commit fails with `ERR_4002`.

Low-stock alerts fire when available stock reaches the threshold (default 10 units) and are sent to
your configured webhook and email.

## Webhooks

We sign every webhook with HMAC-SHA256. The header is
`X-OrderFlow-Signature: t=<unix_ts>,v1=<hex>`; compute the HMAC over `"<t>.<raw body>"` using your
signing secret and reject timestamps older than **5 minutes**. Failed deliveries are retried up
to **8 times over about 24 hours** (30s, 2m, 10m, 30m, 1h, 3h, 6h, 12h).

## Errors

| Code | Name | HTTP |
|---|---|---|
| ERR_1001 | invalid_request | 422 |
| ERR_1002 | missing_idempotency_key | 400 |
| ERR_2001 | order_not_found | 404 |
| ERR_2002 | order_state_conflict | 409 |
| ERR_3001 | payment_declined | 402 |
| ERR_3002 | payment_provider_timeout | 504 |
| ERR_3010 | refund_window_expired | 409 |
| ERR_3011 | refund_amount_exceeds_paid | 422 |
| ERR_4001 | insufficient_stock | 409 |
| ERR_4002 | reservation_expired | 409 |
| ERR_5001 | rate_limited | 429 |
| ERR_9000 | internal_error | 500 |

Always branch on `code`, not on `message`.
