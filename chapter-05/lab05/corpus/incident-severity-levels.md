---
id: incident-severity-levels
title: Incident severity levels and response targets
owner: Site Reliability Engineering
updated: 2026-01-15
status: current
---
# Incident severity levels and response targets

## SEV1
Customer-facing outage of payments, cards or online banking, or a confirmed data breach. Response target: an engineer acknowledges within 15 minutes. The duty executive is notified within 30 minutes.

## SEV2
Degraded customer-facing service, or an internal outage that blocks a whole department. Response target: acknowledgement within 1 hour.

## SEV3
Internal issue with a workaround. Response target: next business day.

## Who declares
Any on-call engineer can declare a SEV2 or SEV3. A SEV1 is declared by the incident commander on duty.
