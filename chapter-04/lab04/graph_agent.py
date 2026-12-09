#!/usr/bin/env python3
"""Lab 4: the Lab 3 agent rebuilt as a LangGraph graph, plus one thing your hand loop cannot do yet:
pause for human approval, survive a process exit, and resume later.

Part A, same 20 tasks as Lab 3 (same tools, grading and summary, so the numbers are comparable):
    uv run graph_agent.py --tasks tasks.json --verify
    uv run graph_agent.py --tasks tasks.json --only sql-revenue --trace     # watch one task step by step
Part B, durable approval (send_email is the only tool with a side effect, and it is gated):
    uv run graph_agent.py "Email support-lead@example.com a summary of customer 2's open tickets" --thread demo1
    uv run graph_agent.py --resume demo1 --approve            # or: --reject "wrong recipient"
    uv run graph_agent.py --history demo1                     # every checkpoint the graph saved

What is reused from Lab 3 unchanged: tools.py, fixtures.py, tasks.json and, from agent.py, execute()
(argument checks, repeated-call guard, actionable errors), grade(), ungrounded() and summarise().
So any difference you measure comes from the orchestration, not from the tools.
"""
import argparse, json, operator, os, sys, time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

import agent   # Lab 3 harness: execute, grade, ungrounded, summarise, save_csv, select_tasks
import tools

load_dotenv()
HERE = Path(__file__).parent
DB = HERE / "data" / "checkpoints.db"
OUTBOX = HERE / "outbox" / "sent.jsonl"


# ------------------------------------------------------------------ the one tool with a side effect
def send_email(to: str, subject: str, body: str) -> str:
    """Writes to outbox/sent.jsonl instead of a mail server, so the lab stays offline and you can see what 'happened'."""
    if "@" not in to or " " in to.strip():
        raise ValueError(f"'{to}' is not an email address")
    OUTBOX.parent.mkdir(exist_ok=True)
    with OUTBOX.open("a") as f:
        f.write(json.dumps({"t": datetime.now().isoformat(timespec="seconds"), "to": to, "subject": subject, "body": body}) + "\n")
    return f"sent to {to}"


SEND_EMAIL_SCHEMA = {"type": "function", "function": {
    "name": "send_email",
    "description": "Send an email. Has a side effect, so a human must approve every call before it runs.",
    "parameters": {"type": "object", "required": ["to", "subject", "body"], "properties": {
        "to": {"type": "string", "description": "One email address"},
        "subject": {"type": "string"}, "body": {"type": "string", "description": "Plain text"}}}}}
NEEDS_APPROVAL = {"send_email"}    # policy lives in the harness, not in the prompt


def build_toolset(actions: bool) -> tools.ToolSet:
    ts = tools.build_toolset()      # Lab 3's five read-only tools, 'good' descriptions
    if actions:
        ts.schemas.append(SEND_EMAIL_SCHEMA)
        ts.registry["send_email"] = send_email
    return ts


# ------------------------------------------------------------------ 1. STATE: what the framework persists for you
class State(TypedDict):
    messages: Annotated[list, add_messages]          # reducer: new messages are appended, not overwritten
    steps: Annotated[int, operator.add]              # reducers on counters: each node returns a delta
    tokens_in: Annotated[int, operator.add]
    tokens_out: Annotated[int, operator.add]
    tool_calls: Annotated[int, operator.add]
    tool_errors: Annotated[int, operator.add]
    seen: Annotated[list, operator.add]              # Lab 3's repeated-call guard, now part of saved state
    decisions: dict                                  # tool_call_id -> "approve" | "reject: reason"
    stop: str


def _as_openai_call(tc: dict):
    """Adapter so Lab 3's execute() can run a LangChain tool call unchanged."""
    return SimpleNamespace(id=tc["id"], function=SimpleNamespace(name=tc["name"], arguments=json.dumps(tc["args"])))


# ------------------------------------------------------------------ 2. NODES and EDGES: the loop, drawn as a graph
def build_graph(llm, toolset: tools.ToolSet, settings: dict, checkpointer, deadline: float | None = None):
    model = llm.bind_tools(toolset.schemas)

    def call_model(state: State):                                       # REASON
        msg = model.invoke(state["messages"])
        u = msg.usage_metadata or {}
        out = {"messages": [msg], "steps": 1, "tokens_in": u.get("input_tokens", 0), "tokens_out": u.get("output_tokens", 0)}
        if (msg.response_metadata or {}).get("finish_reason") == "length":
            out["stop"] = "truncated"
        elif not msg.tool_calls and not msg.invalid_tool_calls:
            out["stop"] = "final"
        return out

    def route_after_model(state: State) -> str:                         # the guards, as edges
        last = state["messages"][-1]
        if state.get("stop") in ("final", "truncated"):
            return END
        if state["tokens_in"] + state["tokens_out"] > settings["max_tokens"]:
            return "budget"
        if deadline and time.time() > deadline:
            return "timeout"
        if any(tc["name"] in NEEDS_APPROVAL for tc in last.tool_calls):
            return "approve"
        return "tools"

    def approve(state: State):                                          # HUMAN IN THE LOOP
        last = state["messages"][-1]
        pending = [{"id": tc["id"], "tool": tc["name"], "args": tc["args"]}
                   for tc in last.tool_calls if tc["name"] in NEEDS_APPROVAL]
        # interrupt() saves a checkpoint and stops the run. The process may exit; days later,
        # Command(resume=...) re-enters THIS node and interrupt() returns the human's answer.
        answer = interrupt({"question": "Approve these actions?", "actions": pending})
        verdict = "approve" if answer.get("approve") else f"reject: {answer.get('reason') or 'no reason given'}"
        return {"decisions": {p["id"]: verdict for p in pending}}

    def run_tools(state: State):                                        # ACT, then OBSERVE
        last = state["messages"][-1]
        seen = {tuple(k) for k in state.get("seen") or []}   # tuples come back as lists from the checkpoint store
        before = set(seen)
        decisions = state.get("decisions") or {}
        out, errors = [], 0
        for tc in last.invalid_tool_calls:                              # unparseable arguments: tell the model
            out.append(ToolMessage(tool_call_id=tc["id"], content="ERROR: arguments were not valid JSON. Send a JSON object."))
            errors += 1
        for tc in last.tool_calls:
            verdict = decisions.get(tc["id"], "approve" if tc["name"] not in NEEDS_APPROVAL else "reject: not reviewed")
            if verdict == "approve":
                result = agent.execute(_as_openai_call(tc), seen, toolset)
            else:
                result = f"ERROR: a human rejected this action ({verdict.split(':', 1)[1].strip()}). Do not retry it; tell the user."
            errors += result.startswith("ERROR")
            out.append(ToolMessage(tool_call_id=tc["id"], content=result))
        n = len(last.tool_calls) + len(last.invalid_tool_calls)
        return {"messages": out, "tool_calls": n, "tool_errors": errors, "seen": [list(k) for k in sorted(seen - before)]}

    def route_after_tools(state: State) -> str:
        return "stop_steps" if state["steps"] >= settings["max_steps"] else "model"

    def stopper(reason):
        return lambda state: {"stop": reason}

    g = StateGraph(State)
    g.add_node("model", call_model)
    g.add_node("approve", approve)
    g.add_node("tools", run_tools)
    for r in ("budget", "timeout", "stop_steps"):
        g.add_node(r, stopper("max_steps" if r == "stop_steps" else r))
        g.add_edge(r, END)
    g.add_edge(START, "model")
    g.add_conditional_edges("model", route_after_model, ["approve", "tools", "budget", "timeout", END])
    g.add_edge("approve", "tools")
    g.add_conditional_edges("tools", route_after_tools, ["model", "stop_steps"])
    return g.compile(checkpointer=checkpointer)


def initial_state(task: str) -> dict:
    return {"messages": [SystemMessage(agent.SYSTEM), HumanMessage(task)], "steps": 0, "tokens_in": 0, "tokens_out": 0,
            "tool_calls": 0, "tool_errors": 0, "seen": [], "decisions": {}, "stop": ""}


# ------------------------------------------------------------------ plumbing
def make_llm(profile: str, settings: dict, timeout: float):
    from langchain_openai import ChatOpenAI
    p = profile.upper()
    base, key, model = (os.getenv(f"{p}_{k}", "") for k in ("BASE_URL", "API_KEY", "MODEL"))
    if not (base and model):
        sys.exit(f"Profile '{profile}' is not configured: set {p}_BASE_URL and {p}_MODEL in .env")
    temp = os.getenv("TEMPERATURE", "0")
    kw = {"temperature": float(temp)} if temp != "" else {}
    llm = ChatOpenAI(base_url=base, api_key=key or "none", model=model, max_tokens=settings["max_output"],
                     timeout=timeout, max_retries=1, **kw)
    prices = (float(os.getenv(f"{p}_PRICE_IN") or 0), float(os.getenv(f"{p}_PRICE_OUT") or 0))
    return llm, prices


def summary_of(values: dict, prices: tuple, t0: float) -> dict:
    msgs = values["messages"]
    last = msgs[-1]
    answer = (last.content or "").strip() if values.get("stop") == "final" and isinstance(last, AIMessage) else None
    observed = []
    for m in msgs:
        if isinstance(m, AIMessage):
            observed += [json.dumps(tc["args"]) for tc in m.tool_calls]
        elif isinstance(m, ToolMessage):
            observed.append(str(m.content))
    cost = (values["tokens_in"] * prices[0] + values["tokens_out"] * prices[1]) / 1e6
    return {"answer": answer, "stop": values.get("stop") or "max_steps", "steps": values["steps"],
            "tool_calls": values["tool_calls"], "tool_errors": values["tool_errors"], "max_parallel": max(
                [len(m.tool_calls) for m in msgs if isinstance(m, AIMessage)] or [0]),
            "decoy_calls": 0, "tokens_in": values["tokens_in"], "tokens_out": values["tokens_out"],
            "cost": cost, "seconds": round(time.time() - t0, 1), "observed": "\n".join(observed)}


def _event(node: str, update: dict) -> dict:
    """One log record per node execution: what the node changed, in plain JSON."""
    ev = {"node": node}
    for m in (update or {}).get("messages", []):
        if isinstance(m, AIMessage):
            if m.tool_calls:
                ev["tool_calls"] = [{"name": tc["name"], "args": tc["args"]} for tc in m.tool_calls]
            if m.content:
                ev["text"] = m.content
            ev["tokens"] = [update.get("tokens_in", 0), update.get("tokens_out", 0)]
        elif isinstance(m, ToolMessage):
            ev.setdefault("results", []).append(str(m.content)[:500])
    if (update or {}).get("stop"):
        ev["stop"] = update["stop"]
    return ev


def _show(ev: dict):
    if "tool_calls" in ev:
        for tc in ev["tool_calls"]:
            print(f"     {ev['node']:<6} -> {tc['name']}({json.dumps(tc['args'])[:150]})")
    if "results" in ev:
        for r in ev["results"]:
            print(f"     {ev['node']:<6} <- {r[:150].replace(chr(10), ' ')}")
    if "text" in ev:
        print(f"     {ev['node']:<6} :: {ev['text'][:200].replace(chr(10), ' ')}")
    if "stop" in ev and "text" not in ev:
        print(f"     {ev['node']:<6} stop={ev['stop']}")


def run_once(llm, prices, task: str, settings: dict, actions=False, log=None, trace=False) -> dict:
    """One batch run, in memory, so Part A compares like with like. stream() yields each node's update as it
    happens: the same information your Lab 3 loop logged by hand, which we write to logs/ and optionally print."""
    t0 = time.time()
    graph = build_graph(llm, build_toolset(actions), settings, InMemorySaver(), deadline=t0 + settings["max_seconds"])
    cfg = {"configurable": {"thread_id": "batch"}, "recursion_limit": settings["max_steps"] * 3 + 5}
    if trace:
        print()
    try:
        for chunk in graph.stream(initial_state(task), cfg, stream_mode="updates"):
            for node, update in chunk.items():
                ev = _event(node, update)
                if log:
                    log.write(json.dumps({"t": round(time.time() - t0, 2), **ev}) + "\n")
                if trace:
                    _show(ev)
    except GraphRecursionError:
        pass
    return summary_of(graph.get_state(cfg).values, prices, t0)


def batch(a, settings):
    llm, prices = make_llm(a.profile, settings, a.timeout)
    with open(a.tasks) as f:
        tasks = agent.select_tasks(json.load(f), a.only)
    out = HERE / f"results-graph-{a.profile}.csv"
    (HERE / "logs").mkdir(exist_ok=True)
    logpath = HERE / "logs" / f"{datetime.now():%Y%m%d-%H%M%S}-graph-{a.profile}.jsonl"
    log = logpath.open("w")
    rows = []
    try:
        for t in tasks:
            for k in range(1, a.repeat + 1):
                tag = f" (run {k}/{a.repeat})" if a.repeat > 1 else ""
                print(f"== [{t['id']}]{tag}", end="", flush=True)
                log.write(json.dumps({"task": t["id"], "run": k}) + "\n")
                r = run_once(llm, prices, t["task"], settings, log=log, trace=a.trace)
                verdict = agent.grade(t, r["answer"]) if ("expect" in t or "expect_any" in t or "forbid" in t) else "-"
                bad = agent.ungrounded(r["answer"], t["task"], r["observed"]) if a.verify else []
                if bad and verdict == "PASS":
                    verdict = "UNGROUNDED"
                print(f"  -> {r['stop']} | {r['steps']} steps | {r['tool_calls']} tool calls"
                      f"{' (' + str(r['tool_errors']) + ' failed)' if r['tool_errors'] else ''} | "
                      f"{r['tokens_in']}+{r['tokens_out']} tok | ${r['cost']:.5f} | {r['seconds']}s | {verdict}")
                rows.append({"id": t["id"], "config": "graph", "run": k, "verdict": verdict, "ungrounded": " ".join(map(str, bad)),
                             **{key: r[key] for key in agent.RUN_FIELDS}})
                agent.save_csv(rows, out)
    except KeyboardInterrupt:
        print("\n\nInterrupted: summarising the runs completed so far.")
    log.close()
    if rows:
        print(f"\nSaved {out.name}; step-by-step log in logs/{logpath.name}")
        agent.summarise(rows, a.repeat)


def show_pause(graph, cfg) -> bool:
    snap = graph.get_state(cfg)
    if not snap.interrupts:
        return False
    for action in snap.interrupts[0].value["actions"]:
        args = json.dumps(action["args"], indent=2).replace("\n", "\n  ")
        print(f"\nPAUSED, waiting for a human. Proposed action:\n  {action['tool']}({args})")
    t = cfg["configurable"]["thread_id"]
    print(f"\nState is saved in {DB.relative_to(HERE)}. You can close this terminal. To continue:\n"
          f"  uv run graph_agent.py --resume {t} --approve\n  uv run graph_agent.py --resume {t} --reject \"reason\"")
    return True


def report(graph, cfg, prices, t0):
    v = graph.get_state(cfg).values
    s = summary_of(v, prices, t0)
    print(f"\n-> {s['stop']} | {s['steps']} steps | {s['tool_calls']} tool calls | "
          f"{s['tokens_in']}+{s['tokens_out']} tok (whole thread) | ${s['cost']:.5f}")
    print(f"answer: {s['answer']}")
    if OUTBOX.exists():
        print(f"outbox/sent.jsonl now holds {sum(1 for _ in OUTBOX.open())} email(s)")


def durable(a, settings):
    """Part B: a run that can pause for approval and be resumed by another process."""
    llm, prices = make_llm(a.profile, settings, a.timeout)
    DB.parent.mkdir(exist_ok=True)
    thread = a.resume or a.history or a.thread
    cfg = {"configurable": {"thread_id": thread}, "recursion_limit": settings["max_steps"] * 3 + 5}
    with SqliteSaver.from_conn_string(str(DB)) as saver:
        t0 = time.time()
        graph = build_graph(llm, build_toolset(actions=True), settings, saver, deadline=t0 + settings["max_seconds"])
        if a.history:
            for i, s in enumerate(graph.get_state_history(cfg)):
                last = s.values.get("messages", [])[-1:] or [None]
                kind = type(last[0]).__name__ if last[0] else "-"
                print(f"{i:>3}  {s.created_at[:19]}  next={list(s.next) or ['END']!s:<14} messages={len(s.values.get('messages', [])):<3} last={kind}")
            print("Newest first. Each line is a checkpoint you could resume or fork from (see the lesson).")
            return
        if a.resume:
            snap = graph.get_state(cfg)
            if not snap.interrupts:
                sys.exit(f"Thread '{thread}' is not waiting for approval (next: {list(snap.next) or 'END'}).")
            answer = {"approve": True} if a.approve else {"approve": False, "reason": a.reject}
            graph.invoke(Command(resume=answer), cfg)
        else:
            if graph.get_state(cfg).values:
                sys.exit(f"Thread '{thread}' already exists. Pick a new --thread name, or --resume / --history it.")
            graph.invoke(initial_state(a.task), cfg)
        if not show_pause(graph, cfg):
            report(graph, cfg, prices, t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task", nargs="?")
    ap.add_argument("--tasks", help="JSON task file: Part A batch mode, same as Lab 3")
    ap.add_argument("--thread", default="demo", help="Part B: name of the saved conversation")
    ap.add_argument("--resume", metavar="THREAD", help="Part B: continue a paused thread")
    ap.add_argument("--approve", action="store_true")
    ap.add_argument("--reject", metavar="REASON")
    ap.add_argument("--history", metavar="THREAD", help="Part B: list the checkpoints of a thread")
    ap.add_argument("--trace", action="store_true", help="Part A: print every node's tool calls, results and answer")
    agent.add_common_args(ap)     # --profile --max-steps --max-tokens --max-output-tokens --max-seconds --timeout --repeat --verify --only
    a = ap.parse_args()
    if a.resume and not (a.approve or a.reject):
        ap.error("--resume needs --approve or --reject \"reason\"")
    settings = agent.settings_from(a)
    if a.tasks:
        batch(a, settings)
    elif a.task or a.resume or a.history:
        durable(a, settings)
    else:
        ap.error("give --tasks FILE, a task, --resume THREAD or --history THREAD")


if __name__ == "__main__":
    main()
