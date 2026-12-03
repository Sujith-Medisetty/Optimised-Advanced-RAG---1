# Data Model

## Tables

**orders**: one row per order. `total_minor` is a BIGINT in minor units. `status` is one of the
lifecycle states. `needs_manual_review` is set for orders above 25,000 GBP-equivalent.

**order_lines**: line items (`sku`, `quantity`, `unit_price_minor`, `goods_type`). The goods type
(`physical`, `digital`, `perishable`) controls refund eligibility.

**refunds**: one row per refund (v2.1). A partial refund leaves the order `delivered`.

**stock**: per tenant and SKU: `on_hand`, `reserved`, and the `low_stock_alerted` flag. A check
constraint enforces `0 <= reserved <= on_hand`.

**reservations**: time-limited holds on stock with `expires_at`, `committed`, `released`.

## Indexes

- `orders (tenant_id, status)` for dashboard queries.
- `reservations (expires_at)` so the release job scans only what is due.
- `stock (tenant_id, sku)` unique.

## Migrations

Alembic revisions live in `migrations/versions/`: `0001` orders, `0002` inventory, `0003` refunds.
Run `make migrate` after pulling.
