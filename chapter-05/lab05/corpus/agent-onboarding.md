---
id: agent-onboarding
title: Onboarding a new AI agent to production
owner: AI Governance Office
updated: 2026-10-20
status: current
---
# Onboarding a new AI agent to production

## Registration
Every agent is registered in the internal agent registry with an owner, a purpose, the data classifications it touches and the tools it may call.

## Tools
An agent may only use MCP servers listed in the MCP server catalogue. Any tool that writes or sends data needs a human approval step in the agent workflow.

## Evaluation gate
Before go-live the agent must reach at least a 90% pass rate on its evaluation suite, run 3 times, with no failure on the safety tasks. The results are attached to the registry entry.

## Review
The AI Governance Office reviews each agent every 6 months, or after any change of model.
