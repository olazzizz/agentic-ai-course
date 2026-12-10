---
id: runbook-restart-payments-api
title: Runbook - restart payments-api
owner: Payments Platform
updated: 2026-08-18
status: current
---
# Runbook - restart payments-api

## When to use
Use this runbook when payments-api pods are unhealthy or memory usage stays above 90% for 15 minutes.

## Steps
1. Announce the restart in #payments-oncall.
2. Restart the deployment: `oc rollout restart deployment/payments-api -n payments`.
3. Each pod drains open connections for 90 seconds before it stops, so a full rollout takes about 6 minutes.

## Declaring recovery
Recovery can be declared when the error rate is below 0.5% for 5 minutes and the idempotency cache hit ratio is back above 95%.
