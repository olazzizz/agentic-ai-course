---
id: cloud-cost-tags
title: Cost allocation labels for namespaces
owner: FinOps
updated: 2026-04-28
status: current
---
# Cost allocation labels for namespaces

## Required labels
Every namespace on any cluster must carry the labels `cost-center` and `owner`. The admission policy rejects new namespaces without them.

## Existing namespaces without labels
A weekly scan finds unlabelled namespaces. Their owners get a notice, and the namespace is deleted 14 days after the notice if the labels are still missing.

## Reports
FinOps publishes a monthly cost report per cost center, including GPU hours and AI gateway spend.
