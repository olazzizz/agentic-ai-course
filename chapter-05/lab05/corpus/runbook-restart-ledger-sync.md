---
id: runbook-restart-ledger-sync
title: Runbook - restart ledger-sync
owner: Core Ledger
updated: 2026-08-18
status: current
---
# Runbook - restart ledger-sync

## When to use
Use this runbook when PAY-4471 errors persist for more than 10 minutes and the core ledger itself is healthy.

## Steps
1. Announce the restart in #core-ledger-oncall.
2. Restart the deployment: `oc rollout restart deployment/ledger-sync -n core-ledger`. Never scale ledger-sync to zero: postings in flight would be lost from the retry queue.
3. Wait until all pods are Ready (about 2 minutes).

## Declaring recovery
Recovery can only be declared after the batch job `ledger-reconcile` has finished, which takes about 12 minutes. Until then balances shown to customers may lag.
