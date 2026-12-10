---
id: mcp-server-catalogue
title: Approved MCP server catalogue
owner: AI Governance Office
updated: 2026-11-10
status: current
---
# Approved MCP server catalogue

Only the servers below may be connected to production agents. They run behind the MCP gateway, which applies per-user authorisation.

## Read-only servers
- `jira-mcp`: read issues and comments.
- `confluence-mcp`: search and read pages.
- `postgres-readonly-mcp`: run SELECT queries on reporting replicas.

## Servers with write tools
- `servicenow-mcp`: create and update incidents. Write tools require human approval.
- `mail-mcp`: send internal email. Write tools require human approval; external recipients are blocked.

## Requesting a new server
Open a ticket in the PLAT queue with the label `mcp-server`. A security review is mandatory.
