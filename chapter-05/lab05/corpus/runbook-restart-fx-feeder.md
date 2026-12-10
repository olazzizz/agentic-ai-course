---
id: runbook-restart-fx-feeder
title: Runbook - restart fx-feeder
owner: Market Data
updated: 2026-08-18
status: current
---
# Runbook - restart fx-feeder

## When to use
Use this runbook when PAY-5003 (stale FX rate) errors appear and both market data providers report healthy.

## Steps
1. Announce the restart in #marketdata-oncall.
2. Restart the deployment: `oc rollout restart deployment/fx-feeder -n market-data`.
3. Rates normally refresh within 5 minutes of the restart.

## Declaring recovery
Recovery can be declared when the newest rate is less than 2 minutes old. If rates are still stale 15 minutes after the restart, escalate to the Market Data engineering manager.
