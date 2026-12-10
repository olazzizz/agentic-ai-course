---
id: vector-store-standard
title: Platform standard for vector stores
owner: Platform Engineering
updated: 2026-10-01
status: current
---
# Platform standard for vector stores

## Default choice
Use pgvector on the shared PostgreSQL service for collections up to 5 million vectors. It is backed up with the rest of PostgreSQL and needs no extra skills.

## When to use Milvus
Use the shared Milvus service for collections above 5 million vectors, or when you need sparse and dense hybrid search at high query rates.

## Embedding model
The standard embedding model is `granite-embedding-english-r2`, served behind the AI gateway. Changing the model means re-embedding the whole collection, so record the model name with each collection.

## Requesting a collection
Open a ticket in the PLAT queue with the label `vector-store`.
