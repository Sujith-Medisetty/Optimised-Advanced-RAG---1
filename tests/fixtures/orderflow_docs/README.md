# OrderFlow

OrderFlow is the order-management backend sold by Marlowe Systems to mid-size online retailers.
It covers the path from checkout to fulfilment: **orders**, **payments**, **inventory**, and
**notifications**.

Current release: **v2.2.1** (see [CHANGELOG](CHANGELOG.md)).

## Quick start

```bash
make dev          # start Postgres + Redis via docker compose
make migrate      # run Alembic migrations
make run          # uvicorn on http://localhost:8000
make test         # unit tests (no database required)
```

Interactive API docs are served at `/docs` once the app is running. All public routes live
under the `/v2` prefix. The old `/v1` prefix is deprecated and will be removed on 2026-06-30.

## Layout

| Path | Purpose |
|---|---|
| `src/orderflow/api/` | FastAPI routers, dependencies, middleware, request/response schemas |
| `src/orderflow/orders/` | Order model, state machine, order service |
| `src/orderflow/payments/` | Charges, refunds, retry schedule, provider adapters, webhook signing |
| `src/orderflow/inventory/` | Stock levels, reservations, low-stock alerts |
| `src/orderflow/notifications/` | Email/SMS/webhook dispatch and templates |
| `src/orderflow/jobs/` | Celery app, tasks, and the beat schedule |
| `src/orderflow/core/` | Config, DB session, errors, idempotency, money, security helpers |
| `migrations/` | Alembic migrations |
| `docs/` | Architecture, API guide, runbooks, ADRs |

## Design principles

1. **Money is integers.** Amounts are stored and passed as integer minor units (pence/cents).
   See `core/money.py` and ADR-0003.
2. **Business rules are pure.** Eligibility, state transitions, and retry schedules are plain
   Python with no framework imports, so they are cheap to test.
3. **Every mutation is idempotent.** Clients send an `Idempotency-Key`; we keep keys for 24 hours.
4. **Fail loudly with a code.** Errors carry stable `ERR_xxxx` codes (see `core/errors.py`).

## Configuration

Copy `.env.example` to `.env`. Settings are loaded by `core/config.py` (Pydantic Settings).
Never commit real credentials.

## Contributing

Branch from `develop`, use conventional commits, and open a PR needing two approvals.
Production deploys happen Tuesdays and Thursdays at 11:00 UK time, with a freeze in the last
week of December.
