---
id: config-reference-payments
title: Configuration reference - payments and ledger services
owner: Payments Platform
updated: 2026-04-02
status: current
---
# Configuration reference - payments and ledger services

All keys are set in the service ConfigMap. Changes need a pull request reviewed by the owning team.

## Retry settings
- `payments.retry.maxAttempts`: maximum attempts for a failed downstream call. Default 5.
- `payments.retry.maxBackoffMs`: upper bound of the exponential backoff between attempts, in milliseconds. Default 8000.
- `payments.retry.jitter`: adds random jitter to the backoff. Default true.

## Ledger settings
- `ledger.sync.ackTimeoutSec`: seconds ledger-sync waits for the ledger acknowledgement before raising PAY-4471. Default 30.
- `ledger.sync.batchSize`: postings sent per batch. Default 200.
