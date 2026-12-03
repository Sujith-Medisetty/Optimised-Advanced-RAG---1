# OrderFlow Architecture (v2.x)

OrderFlow is a modular monolith packaged as one Python distribution, deployed as three process
types from one image: the **API** (FastAPI/uvicorn), the **worker** (Celery) and the **beat**
scheduler (Celery beat). PostgreSQL 15 is the system of record and Redis 7 is the broker.

```
 client --HTTPS--> API pods --> PostgreSQL
                     |  \--> Redis (broker, rate-limit state)
                     v
                 Celery workers --> payment providers (Payflow, BackupPay)
                     |          \-> customer webhooks / email / SMS
                 Celery beat (schedules)
```

## Packages

| Package | Responsibility |
|---|---|
| `api` | HTTP routers, auth dependency, rate-limit and request-id middleware, schemas |
| `orders` | Order domain objects, the lifecycle state machine, `OrderService`, repositories |
| `payments` | Charge/refund use-cases, refund eligibility rules, retry schedule, provider adapters, webhook signing |
| `inventory` | Stock levels, time-limited reservations, low-stock alerts |
| `notifications` | Templates, channel dispatcher, outbound webhook delivery with backoff |
| `jobs` | Celery app, tasks and beat schedule |
| `core` | Settings, DB session, error catalogue, idempotency, money, security helpers |

## Layering rule

Business rules (`state_machine`, `refunds`, `retries`, `reservations`, `signing`, `money`) are
plain Python with **no framework imports**. Services orchestrate them and talk to repositories
through `Protocol` interfaces. SQLAlchemy and FastAPI appear only at the edges. This keeps the
unit-test suite fast (no database) and makes rules easy to reason about.

## Request flow: creating and paying an order

1. `POST /v2/orders` with an `Idempotency-Key`. Auth resolves the tenant and tier; the rate
   limiter checks the key's tier budget.
2. `OrderService.create_order` validates the lines (1-200 items, positive quantities) and flags
   orders above 25,000 GBP-equivalent for manual review.
3. The client reserves stock with `POST /v2/inventory/reservations` (default TTL 15 minutes).
4. `POST /v2/orders/{id}/pay` calls `PaymentService.charge_order`. The `ProviderRouter` tries
   Payflow; on a **timeout** it falls back to BackupPay. A **decline** never falls back.
5. On a retryable failure the service schedules a retry after 1, 5, then 30 minutes. After the
   third failed retry the order moves to `payment_failed` and the customer is notified.
6. On success the order becomes `paid`; the reservation is committed and fulfilment begins.

## Background jobs

| Task | Schedule | Purpose |
|---|---|---|
| `release_expired_reservations` | every minute | Free stock held by reservations past TTL |
| `cancel_unpaid_orders` | every 5 minutes | Cancel orders unpaid for 30 minutes |
| `deliver_webhook` | on demand | Signed delivery, 8 attempts over about 24 hours |
| `retry_payment` | on demand | Re-attempt a failed charge on the 1m/5m/30m schedule |

## Data retention

Orders: 7 years. Audit logs: 13 months. Idempotency keys: 24 hours. Webhook delivery logs:
30 days.

## Scaling notes

The API is stateless and scales horizontally. Rate-limit counters live in Redis in production.
Hot paths (reservations) serialise per SKU using row-level locks (see ADR-0004). PostgreSQL
read replicas serve the list endpoints.
