# Agentic AI & MCP: Zero to Hero

**Audience:** a Solution Architect who must design, size, secure and explain agentic AI solutions to customers, and prototype them personally.
**Goal:** be ready for pre-sales conversations: know the options, the decision criteria and the trade-offs well enough to build architecture options that meet customer requirements.
**Balance:** vendor-neutral first (Parts 1 to 4), Red Hat second (Part 5), customer work last (Part 6).
**Pace:** 16 chapters, each about 60 to 90 minutes of reading plus **one essential lab of at most about 75 minutes, done in one sitting**. About 8 weeks at 5 h/week. **Fast track (4 weeks):** Ch 1, 2, 3, 4, 7, 8, 10, 12, 15, 16.
**Cost target:** $0, hard cap about $25 for the whole path. Every lab targets an OpenAI-compatible endpoint (`base_url` + `model`), so local, free and paid models are interchangeable.

> This field moves monthly. Verify versions, free tiers and product support status (GA vs Technology Preview vs Developer Preview) before relying on them or quoting them to customers. Last reviewed: December 2026.

## How each chapter is built

From Chapter 4 on, every chapter follows the same format, so it fits into an evening or a gap between meetings:

- **Lessons** with the key **for / against / choose when** of each option where the decision arises, and an **Architect's call** box with a recommendation.
- **A customer conversation kit** where it applies: discovery questions, a scoring matrix, typical customer profiles, objection handling and red flags.
- **One essential lab**, sized for a single sitting (about 60 to 75 minutes, a few cents at most). It practises the one thing that matters most for customer conversations, usually building on the previous lab's code so setup stays short.
- **Go further:** an optional menu of free tutorials and exercises, each with time and cost, chosen **per customer need** (for example "if your customer is a Java shop, do this"). It is not a to-do list.
- **Self-check** with answers, **sources**, and quick-reference **appendices** for preparing customer meetings.

Labs 1 to 3 were written before this format and are longer (2 to 4 h each).

## Repository layout

```
agentic-labs/
├── SYLLABUS.md
├── chapter-00/lab-00-environment.html   # one-time workstation setup
├── chapter-NN/
│   ├── chapter-NN-<topic>.html          # the lessons (open in a browser)
│   └── labNN/                           # lab code; copy .env.example to .env (never commit .env)
└── lab-env/                             # shared, optional cluster + OpenRouter toolkit
```

Commands in a lab folder reach the shared toolkit at `../../lab-env/`. Each new lab usually starts with `cp ../../chapter-NN/labNN/.env .env` from the previous lab.

## Cost strategy

| Tier | What | Cost |
|---|---|---|
| Local models | Ollama, or RamaLama / Podman AI Lab; 3 to 8B models (Qwen3, Llama, Granite). Slow on CPU, and small models are unreliable at tool calling | $0 |
| Free API tiers | Google AI Studio, GitHub Models, Groq, OpenRouter `:free` models; rate-limited, subject to change | $0 |
| Cheap paid API | Small, fast, tool-capable models. Set a **hard spend limit** in the provider console | about $10 in total |
| Kubernetes | `kind` locally, the free Red Hat Developer Sandbox, or a disposable OpenShift cluster via `lab-env/` | $0 to cluster cost |
| GPU | Not needed for the essential labs. Optional in Chapter 13's Go further (free Colab tier or a few spot hours) | $0 to $5 |

**Cluster labs:** 9, 14, 15. Prepared manifests keep each one within a single sitting; run them in one cluster session if you can and destroy the cluster afterwards.

---

## Part 1: Foundations

### Chapter 1: LLM essentials for architects
- 1.1 How LLMs behave: tokens, context window, sampling, non-determinism, hallucination
- 1.2 Model landscape: closed vs open-weight, reasoning models, SLMs, multimodal; selection criteria
- 1.3 Key techniques: prompting, structured outputs, RAG vs fine-tuning vs prompt engineering
- 1.4 Economics: input vs output pricing, prompt caching, batch APIs, why agents multiply cost

**Lab 1 (2 h, $0):** compare a local and a hosted model on latency, tokens/s, cost and JSON-schema reliability.

### Chapter 2: From LLM to agent
- 2.1 Workflow vs agent; autonomy as a spectrum
- 2.2 The agent loop: ReAct, stop conditions, tool errors as observations
- 2.3 Building blocks: model, instructions, tools, memory, guardrails, orchestration
- 2.4 Patterns: chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer, plan-and-execute, reflection
- 2.5 When not to use agents

**Lab 2 (3 h, about $0.10):** an agent loop from scratch (about 100 lines), with guards, tracing and a workflow comparison.

## Part 2: Building agents

### Chapter 3: Tool use and function calling
- 3.1 Mechanics: schemas, calls, results, parallel calls; where MCP fits
- 3.2 Tool design: naming, descriptions as prompts, granularity, actionable errors, idempotency
- 3.3 Tool categories and where a tool lives: in-process, REST, local or remote MCP server, agent-as-tool, gateway; sandboxing options
- 3.4 Failure modes: wrong tool, bad arguments, loops, tool overload, prompt injection

**Lab 3 (3 to 4 h, $0 to $1):** extend Lab 2 with 5 tools (calculator, file, SQLite, REST, web page) over offline fixtures; 20 graded tasks; seven experiments that break descriptions, add decoy tools and remove safeguards.

### Chapter 4: Agent frameworks landscape
- 4.1 What a framework adds around the loop (state, approval, durability, orchestration, integrations, runtime) and what it does not
- 4.2 The map in five families: graph (LangGraph, Microsoft Agent Framework, LlamaIndex Workflows, CrewAI Flows), role-based (CrewAI Crews), code-first SDKs (OpenAI Agents SDK, Pydantic AI, Google ADK, AWS Strands, smolagents), agent harnesses (Claude Agent SDK, OpenAI sandbox agents, Deep Agents), JVM (Quarkus LangChain4j, Spring AI 2.0); plus Kubernetes-native platforms and low-code builders
- 4.3 Decision criteria: control flow, state and durability, human in the loop, observability, model portability, language fit, licence and sponsor risk
- 4.4 Build vs adopt vs low-code vs managed agent services
- 4.5 Framework neutrality and the Red Hat position
- 4.6 Customer conversation kit: discovery questions, scoring matrix, profiles, objections

**Lab 4 (60 to 75 min, under $0.10):** run the Lab 3 agent as a LangGraph graph on the same 20 tasks and compare; pause for human approval, exit the process and resume from a saved checkpoint; write a one-page framework recommendation for a fictional bank (model answer included).
**Go further:** Quarkus LangChain4j workshop, LangChain Academy, CrewAI, Pydantic AI durable execution, Microsoft Agent Framework, Google ADK with A2A, OGX, kagent / Kagenti.

### Chapter 5: Context engineering, memory and RAG
- 5.1 Context engineering: what fills the window; write, select, compress, isolate; context rot; what MCP tool lists cost
- 5.2 Memory: short-term, semantic, episodic, procedural; hot-path vs background writing; framework stores, memory services, provider memory; GDPR and memory poisoning
- 5.3 RAG done right (parsing with Docling, chunking, hybrid search, reranking, metadata and permission filters, citations, evaluation), agentic RAG, and retrieval exposed through MCP
- 5.4 Vector stores: pgvector, Milvus, Qdrant, existing search engines; when Postgres is enough; OGX vector stores on OpenShift AI
- 5.5 Skills and instruction files (`AGENTS.md`, Agent Skills, both now at the Agentic AI Foundation)
- 5.6 Customer kit: discovery questions, technique-by-need table (RAG, fine-tuning, tools, skills, long context), profiles, objections

**Lab 5 (about 75 min, $0 to a few cents):** a fictional bank's knowledge base with planted traps (paraphrases, error codes, near-duplicate runbooks, superseded policies, multi-hop questions, an injected vendor page). Part A scores six retrieval pipelines (BM25, dense, hybrid, reranker, metadata filter) on 20 questions with local models, no LLM. Part B compares classic and agentic RAG on the same retriever. Part C: a one-page design for a fictional insurer (model answer included).
**Go further:** Docling, pgvector hybrid search in SQL, OGX vector stores, Milvus, a compaction experiment on a long Lab 4 thread, LangGraph store or Mem0, contextual retrieval, writing a skill.

### Chapter 6: Multi-agent systems and A2A
- 6.1 Why and why not: specialization and context isolation vs cost, complexity, compounding errors
- 6.2 Topologies: supervisor, hierarchical, swarm/handoff, blackboard, human in the loop
- 6.3 The A2A protocol: Agent Cards, tasks, streaming; how it complements MCP (MCP = agent to tool, A2A = agent to agent); framework support
- 6.4 Long-running and asynchronous agents: durable execution, checkpoints, resumption
- 6.5 Customer kit: when to say no to multi-agent

**Lab 6 (about 75 min, $0 to $0.50):** split the Lab 4 agent into a supervisor and one specialist, expose the specialist over A2A, and compare token cost and pass rate with the single agent.
**Go further:** an A2A call between two different frameworks (for example ADK and LangGraph); a durable-execution engine for a multi-day workflow.

## Part 3: The MCP track

### Chapter 7: MCP fundamentals
- 7.1 Why MCP: the N×M problem becomes N+M; neutral governance under the Linux Foundation
- 7.2 Architecture: host, client, server; JSON-RPC 2.0
- 7.3 Server primitives: tools, resources, prompts
- 7.4 Client features and extensions: elicitation, tasks, MCP Apps
- 7.5 Transports: stdio vs Streamable HTTP
- 7.6 The 2026-07-28 revision: stateless core, no sessions, and what that means for scaling on Kubernetes

**Lab 7 (about 45 min, $0):** connect an existing MCP server to a host, inspect the traffic with MCP Inspector, call its tools by hand.

### Chapter 8: Building MCP servers and clients
- 8.1 Build a server (Python, TypeScript or Java SDK; Quarkus MCP Server for Java shops)
- 8.2 Design principles: tools around user tasks, concise outputs, read-only vs mutating
- 8.3 Wrapping existing systems (OpenAPI to MCP is a start, not a finish)
- 8.4 Build a client with dynamic discovery and allow-lists
- 8.5 Testing: Inspector, in-memory transport, contract tests, tool-selection evals

**Lab 8 (about 75 min, $0):** turn the Lab 3 tools into an MCP server and point the Lab 4 agent at it instead of in-process tools; run the 20 tasks again to prove nothing changed.
**Go further:** the same server in Java with Quarkus; tests and a container image with Podman.

### Chapter 9: MCP in the enterprise
- 9.1 Remote deployment and horizontal scaling
- 9.2 Authorization: OAuth 2.1, resource indicators, token exchange / on-behalf-of
- 9.3 MCP gateways as the central policy point (including Red Hat's MCP Gateway, Technology Preview in OpenShift AI 3.5)
- 9.4 Catalogs, registries and governance
- 9.5 Build vs buy vs consume; customer kit

**Lab 9 (75 to 90 min, $0, cluster):** with prepared manifests, put the Lab 8 server behind Keycloak on `kind` with two replicas and route it through a gateway with a per-user tool allow-list and an audit log.

### Chapter 10: MCP and agent security
- 10.1 Threat model: prompt injection, tool poisoning, rug pulls, confused deputy, exfiltration, supply chain, SSRF
- 10.2 The lethal trifecta: private data, untrusted content, external communication
- 10.3 Mitigations: least privilege, approval gates, sandboxing, egress policy, pinning, audit
- 10.4 Frameworks: OWASP LLM and Agentic guidance, MITRE ATLAS
- 10.5 Customer kit: a 30-minute threat-model template

**Lab 10 (about 60 min, $0):** attack your own stack (indirect injection, malicious tool description, exfiltration attempt), apply two structural mitigations, and record before and after.

## Part 4: Production

### Chapter 11: Evaluation and observability
- 11.1 Why evals are the hardest part
- 11.2 Eval types: tool unit tests, task success, trajectory, LLM-as-judge, regression
- 11.3 Benchmarks worth knowing, and why to trust your own evals more
- 11.4 Observability: traces, cost and latency per run, OpenTelemetry GenAI conventions, Langfuse / Phoenix

**Lab 11 (about 75 min, $0 to $0.50):** add OpenTelemetry tracing to the Lab 4 agent with a local backend, and turn the 20 tasks into a two-model cost and success comparison.
**Go further:** extend to 30+ tasks with an LLM-as-judge; Red Hat's evaluation tooling on OpenShift AI.

### Chapter 12: Guardrails, safety and governance
- 12.1 Guardrail layers and open options (NeMo Guardrails, TrustyAI and others)
- 12.2 Agent identity: non-human identities, scopes, workload identity (SPIFFE), token exchange
- 12.3 Governance and regulation: risk classification, sovereignty, EU AI Act basics, ISO 42001, NIST AI RMF
- 12.4 Human oversight patterns

**Lab 12 (about 60 min, $0):** add PII redaction and a topic guardrail to the Lab 4 agent (approval is already there); write a one-page agent risk card.

### Chapter 13: Inference, serving and cost engineering
- 13.1 Serving engines: vLLM, SGLang, llama.cpp, Red Hat AI Inference Server
- 13.2 Optimization: quantization, speculative decoding, prefix/KV caching, LoRA, model routing
- 13.3 Distributed inference: parallelism, prefill/decode disaggregation, llm-d
- 13.4 Sizing rules of thumb for agent workloads
- 13.5 TCO: API vs self-hosted break-even; customer kit

**Lab 13 (about 60 min, $0, no GPU):** build a sizing and break-even calculator from public specs and your own Lab 4 token measurements, and size 200 concurrent agent users with stated assumptions.
**Go further (GPU, $0 to $5):** serve a small model with vLLM and benchmark 1/8/32 concurrency with and without prefix caching.

## Part 5: Platform and Red Hat

### Chapter 14: Kubernetes-native agent platforms
- 14.1 Why agents need a platform
- 14.2 Building blocks: operators, KServe, gateways, Keycloak/SPIFFE, OpenTelemetry, GitOps
- 14.3 Open projects: OGX (formerly Llama Stack), Kagenti, kagent, KServe, llm-d
- 14.4 Sandboxing agent-executed code

**Lab 14 (75 to 90 min, $0, cluster):** with prepared manifests, deploy the MCP server and the agent as separate workloads on `kind` with a NetworkPolicy, secrets and an OTel collector.
**Go further:** Argo CD for the same deployment; Kagenti or kagent on the same cluster.

### Chapter 15: The Red Hat AI portfolio for agentic workloads
- 15.1 Portfolio map: Red Hat AI Inference Server, RHEL AI, OpenShift AI, llm-d
- 15.2 Agents on OpenShift AI: bring your own framework; OGX (formerly Llama Stack) Responses and RAG APIs; Gen AI Studio; agent catalog
- 15.3 MCP on OpenShift AI: MCP Gateway, catalog, lifecycle and registry; Red Hat MCP servers and agentic operations
- 15.4 Agent runtime and identity: OpenShell sandboxing, SPIFFE/SPIRE, token exchange; guardrails and evaluation
- 15.5 Platform engineering angle: Developer Hub, GitOps, Service Mesh, Keycloak, Connectivity Link, Advanced Cluster Security
- 15.6 Deployment footprints: on-premises, air-gapped, sovereign, hybrid, edge
- 15.7 Honest positioning against hyperscaler managed agent services, with a current GA / Technology Preview / Developer Preview map

**Lab 15 (about 90 min, $0, Developer Sandbox or cluster):** deploy the Lab 4 agent on OpenShift, call a model through OGX's Responses API with your MCP server as a tool.
**Go further:** RamaLama / Podman AI Lab with Granite locally; agentic-operations demo with the OpenShift/Kubernetes MCP server; Kagenti.

## Part 6: The architect's toolkit

### Chapter 16: Solution design, customer engagement and capstone
- 16.1 Use-case qualification: value, feasibility, risk
- 16.2 Discovery workshop: consolidating the conversation kits from every chapter
- 16.3 Reference architectures: RAG assistant, ops agent with MCP gateway, multi-agent with A2A, air-gapped sovereign
- 16.4 Maturity model and matching governance
- 16.5 Delivery: PoC design with an eval set from day 1, FinOps, change management
- 16.6 Objection handling

**Capstone (4 to 6 h over two or three sittings, $0 to $2):** for a fictional regulated customer, an architecture document with options and decision criteria, a sizing and TCO estimate, a threat model, a one-page executive summary and a 15-minute demo built from your existing lab code.
**Go further:** a full prototype on Kubernetes with an authenticated MCP gateway and a 30+ task eval report.

---

## Self-assessment checkpoints

| After | Can you... |
|---|---|
| Ch 2 | explain on a whiteboard the difference between a workflow and an agent, and when you would refuse to use an agent? |
| Ch 4 | place any framework a customer names in one of five families, run a framework decision with explicit criteria, and say what the platform should own instead? |
| Ch 6 | justify single-agent vs multi-agent on cost, latency and reliability? |
| Ch 10 | produce a threat model for an MCP-based agent in 30 minutes? |
| Ch 13 | size a GPU footprint for 200 concurrent agent users, with assumptions stated? |
| Ch 15 | position Red Hat against a hyperscaler managed option honestly, including what is GA and what is preview? |
| Ch 16 | run a 45-minute discovery workshop and leave with a qualified use case? |

## Core resources (free)

- **Concepts:** Anthropic *Building effective agents*; OpenAI *A practical guide to building agents*; Hugging Face Agents Course; DeepLearning.AI short courses
- **Frameworks:** LangChain Academy; Quarkus LangChain4j workshop; Microsoft Agent Framework, Google ADK, Pydantic AI and CrewAI docs
- **MCP:** modelcontextprotocol.io (spec, changelog), official SDKs and reference servers, MCP Inspector
- **A2A:** the A2A specification and SDKs (Linux Foundation)
- **Security:** OWASP Top 10 for LLM Applications, OWASP Agentic Security Initiative, Simon Willison on prompt injection
- **Serving and platform:** vLLM, llm-d, OGX (formerly Llama Stack), Kagenti, kagent, KServe docs
- **Red Hat:** developers.redhat.com, Red Hat Developer Sandbox, OpenShift AI and RHEL AI docs, Red Hat AI *What's new, what's next* quarterly decks, RamaLama on GitHub
