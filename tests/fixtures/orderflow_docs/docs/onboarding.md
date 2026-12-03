# Engineering Onboarding

Welcome to the OrderFlow team at Marlowe Systems. This guide gets you from laptop to first PR.

## Day 1: set up

1. Install Python 3.11 and Docker.
2. `git clone` the repo, then `make dev` (starts Postgres 15 and Redis 7).
3. `cp .env.example .env`, then `make migrate` and `make test`. All unit tests should pass without
   a database.
4. Run `make run` and open http://localhost:8000/docs.

## How the code is organised

Read `docs/architecture.md` first. The short version: business rules live in plain-Python modules
(`state_machine`, `refunds`, `retries`, `reservations`), services orchestrate them, and the API
and database sit at the edges.

## A good first task: trace a refund

Follow a refund request end to end:

1. `POST /v2/orders/{id}/refunds` lands in `api/routers/refunds.py`.
2. `PaymentService.refund` calls `validate_refund(order, ...)` to confirm the order is inside the
   refund window and the amount is allowed.
3. The `ProviderRouter` sends the refund to the provider that took the original charge.
4. A refund record is appended; if nothing remains refundable the order becomes `refunded`.

Write a test in `tests/test_refunds.py` for any rule you touch.

## Working agreements

- Branch from `develop`; `main` holds releases. Use conventional commits.
- PRs need **two approvals** and are squash-merged.
- Deploys: Tuesdays and Thursdays at 11:00 UK time. We freeze deploys in the last week of December.
- Environments: dev, staging, prod.

## On-call

The on-call rotation is weekly, with handover on Mondays at 10:00 UK time (primary and
secondary). You shadow for two rotations before joining. SEV1 incidents page the primary within
5 minutes. See the runbooks in `docs/runbooks/`.

## Who to ask

Payments questions: Tomasz Wieczorek's team. Inventory: Aisha Rahman. Infrastructure and
on-call: Kenji Watanabe. Security: Rhys Llewellyn.
