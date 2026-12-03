# Runbook: Payment provider outage

**Severity:** SEV1 if checkout success drops below 90% for 5 minutes, SEV2 otherwise.
**Owner:** Payments team (lead: Tomasz Wieczorek). **Page:** primary on-call within 5 minutes.

## Symptoms

- Spike in `ERR_3002 payment_provider_timeout`.
- Orders stuck in `awaiting_payment`; the retry queue (`payments`) growing.
- Provider status page reports degradation.

## Background

Since v2.0 `ProviderRouter` automatically falls back from Payflow to BackupPay when Payflow
**times out**. Declines are never retried on the second provider. This fallback was added after
INC-2025-031 (2025-03-04), a 47 minute outage that delayed 2,310 orders.

## Triage

1. Check the dashboard "Checkout success rate" and "Provider latency p95".
2. Confirm the fallback is working: BackupPay charge count should rise while Payflow falls.
3. If BackupPay also fails, check its status page and our outbound network (DNS, egress).

## Mitigation

- Fallback working: no action beyond monitoring. Post in `#incidents`.
- Both providers degraded: enable the "queue and retry" banner on the checkout config so customers
  see a pending state. Retries run on the standard schedule: **1 minute, 5 minutes, then
  30 minutes**. After the third failed retry the order becomes `payment_failed` and the customer is
  emailed.
- Do **not** manually mark orders as paid.

## Recovery

1. When the provider recovers, run `celery -A orderflow.jobs.celery_app call
   orderflow.jobs.tasks.retry_payment` for orders in `awaiting_payment` older than 1 hour.
2. Reconcile charges against the provider report before closing the incident.
3. Write the postmortem within 3 working days. SEV1 postmortems are reviewed by the VP Engineering.

## Escalation

Primary on-call, then secondary, then Kenji Watanabe (Platform/SRE lead), then the CTO for SEV1
lasting longer than 60 minutes.
