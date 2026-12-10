---
id: gpu-quota-policy-v2
title: GPU quota policy for the shared AI cluster (2026)
owner: Platform Engineering
updated: 2026-09-01
status: current
---
# GPU quota policy for the shared AI cluster (2026)

## Scope
This policy replaces the 2025 policy. It applies to every team that runs training, fine-tuning or inference on the shared OpenShift AI cluster `ocp-ai-01`.

## Quota
Each team may use up to 4 GPUs (NVIDIA L40S) on the shared cluster without further approval. Above 4 GPUs, the request goes to the Architecture Board, which meets every second Tuesday.

## How to request
Open a ticket in the Jira queue PLAT with the label `gpu-quota`. Platform Engineering approves standard requests within 2 business days.

## Reclaiming idle GPUs
A GPU that stays below 5% utilisation for 72 hours is reclaimed automatically. The owning team receives a notice in its Slack channel 24 hours before.
