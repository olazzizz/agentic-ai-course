---
id: backup-policy
title: Backup and restore policy for platform data services
owner: Platform Engineering
updated: 2026-06-30
status: current
---
# Backup and restore policy for platform data services

## PostgreSQL
Shared PostgreSQL clusters are backed up every 6 hours. Point-in-time recovery is possible for the last 14 days.

## Milvus
Milvus collections are snapshotted daily at 02:00. Snapshots are kept for 7 days.

## Object storage
Buckets with versioning keep old versions for 30 days.

## Restore tests
Each data service must pass a restore test every quarter. Results go to the platform risk register.
