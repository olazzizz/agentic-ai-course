---
id: error-codes-payments
title: Payment platform error codes
owner: Payments Platform
updated: 2026-07-30
status: current
---
# Payment platform error codes

Each code names the service that raises it. To find who to contact, look the service up in the service catalogue.

## PAY-4471
Ledger acknowledgement timeout. Raised by the service `ledger-sync` when the core ledger does not acknowledge a posting within 30 seconds. Payments stay in state PENDING and are retried automatically.

## PAY-4472
Duplicate idempotency key. Raised by `payments-api` when a client sends a second payment with a key that was already used in the last 24 hours. The second payment is rejected; no money moves.

## PAY-5003
Stale FX rate. Raised by `fx-feeder` when the newest exchange rate is older than 10 minutes. Cross-currency payments are held until rates refresh.

## PAY-5101
Sanctions screening unavailable. Raised by `payments-api` when the screening service does not answer. Payments are queued, never released unscreened.
