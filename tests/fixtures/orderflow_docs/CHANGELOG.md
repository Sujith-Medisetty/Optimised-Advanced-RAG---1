# Changelog

All notable changes to OrderFlow. Dates are release dates (YYYY-MM-DD).

## [2.2.1] - 2025-12-16
### Fixed
- Inventory over-selling under high concurrency (INC-2025-077). Reservations now take a
  row-level lock (`SELECT ... FOR UPDATE`) on the stock row before decrementing availability.

## [2.2.0] - 2025-12-09
### Added
- Enterprise OAuth2 client-credentials authentication.
- Low-stock alerts: a webhook and email are sent when available stock drops to the tenant's
  threshold (default 10 units).
### Changed
- `GET /v2/orders` pagination switched from offset/limit to cursor-based (`cursor`, `limit`).
  The `offset` parameter is still accepted for one release and ignored with a warning header.

## [2.1.0] - 2025-09-30
### Added
- Partial refunds: `POST /v2/orders/{id}/refunds` accepts an `amount`; the order stays `delivered`.
### Changed
- Webhook delivery retries extended from 5 to 8 attempts (about 24 hours total).

## [2.0.0] - 2025-06-17
### Breaking
- API prefix moved from `/v1` to `/v2`. `/v1` is deprecated (sunset 2026-06-30).
- Amounts are integer minor units everywhere. Decimal strings are no longer accepted.
- Refund window for physical goods raised from 30 to 45 days.
- Inventory reservation TTL raised from 10 to 15 minutes and made configurable per tenant (5-60).
- `validate_refund` renamed `check_refund_eligibility`.
- Minimum Python version is now 3.11.
### Added
- Second payment provider fallback (INC-2025-031).

## [1.3.0] - 2025-02-25
### Added
- Rate-limit tiers (Starter 60, Growth 300, Enterprise 1200 requests per minute).
### Changed
- `Idempotency-Key` is now required on `POST /orders` and `POST /refunds`.

## [1.2.0] - 2024-11-19
### Added
- Webhook signing with HMAC-SHA256 (`X-OrderFlow-Signature`).
- Notifications service (email, SMS, outbound webhooks).

## [1.1.0] - 2024-07-02
### Added
- Inventory service with stock reservations (fixed 10 minute TTL).

## [1.0.0] - 2024-03-12
- First general availability: orders and payments. Refund window 30 days.
