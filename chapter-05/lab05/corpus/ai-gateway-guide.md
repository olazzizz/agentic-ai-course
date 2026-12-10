---
id: ai-gateway-guide
title: Using the AI gateway
owner: Platform Engineering
updated: 2026-10-05
status: current
---
# Using the AI gateway

## One door for every model
All calls to language models, hosted or self-hosted, go through the AI gateway at `https://ai-gw.fenice.internal/v1`. The gateway speaks the OpenAI-compatible API. Direct calls to provider APIs are blocked by the egress firewall.

## Required header
Every request must carry the header `X-Fenice-Team` with your team identifier. Requests without it are rejected with HTTP 400.

## Budgets and limits
Each team has a monthly budget, configured with `gateway.budget.monthlyEur`. The default is 500 euros. At 80% of the budget the team lead receives an alert; at 100% requests are rejected until the next month or until the budget is raised. The rate limit is 60 requests per minute per team.

## Approved models
The gateway exposes the models in the approved model list. Embedding calls are routed to the self-hosted `granite-embedding-english-r2` model.
