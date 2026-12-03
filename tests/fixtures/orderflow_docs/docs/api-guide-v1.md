# OrderFlow API Guide (v1, deprecated)

> This is the guide for the **v1** API (releases 1.0 - 1.3). v1 was deprecated on 2025-06-17.
> New integrations should use v2: see `api-guide.md`.

Base URL: `https://api.orderflow.example/v1`.

## Money

v1 accepts amounts as **decimal strings**, for example `"10.50"`. Responses return the same format.

## Orders

`POST /orders` creates an order. From v1.3 the `Idempotency-Key` header is required on this
endpoint and on `POST /refunds`. Pagination on `GET /orders` uses `offset` and `limit`.

## Refunds

Orders can be refunded within **30 days** of delivery. After that the API returns
`ERR_3010 refund_window_expired`. Only full refunds are supported in v1; partial refunds arrived
in v2.1.

There is a single window for all goods; v1 does not distinguish digital or perishable items.

## Inventory

Stock reservations (added in v1.1) last a fixed **10 minutes**. The lifetime is not configurable
in v1.

## Webhooks

Webhook signing was added in v1.2 (HMAC-SHA256). Failed deliveries are retried **5 times**.

## Rate limits

Tiers were introduced in v1.3: Starter 60, Growth 300 and Enterprise 1,200 requests per minute.

## Migrating to v2

Change the base path to `/v2`, send amounts as integer minor units, and update your refund-window
logic (45 days for physical goods). See the CHANGELOG entry for 2.0.0 for the full list of breaking
changes.
