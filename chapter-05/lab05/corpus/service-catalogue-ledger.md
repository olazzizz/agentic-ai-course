---
id: service-catalogue-ledger
title: Service catalogue - Core Ledger domain
owner: Core Ledger
updated: 2026-05-12
status: current
---
# Service catalogue - Core Ledger domain

## ledger-sync
Posts payment movements to the core ledger and waits for acknowledgement. Tier 1.
Owning team: Core Ledger. On-call channel: #core-ledger-oncall. PagerDuty schedule: CL-Primary.

## ledger-reconcile
Batch job that reconciles postings after an outage or a restart of ledger-sync. Tier 2.
Owning team: Core Ledger. On-call channel: #core-ledger-oncall.

## statement-builder
Generates monthly customer statements. Tier 3.
Owning team: Statements. Channel: #statements.
