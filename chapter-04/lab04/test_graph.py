"""Offline tests for Lab 4. No model and no API key needed:  uv run python -m unittest test_graph

1-6 drive the graph with a scripted fake model. 7 runs the real CLI twice, as two separate processes,
against a tiny fake OpenAI-compatible server: it proves the pause survives a process exit.
"""
import json, os, subprocess, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import graph_agent as ga

HERE = Path(__file__).parent
SETTINGS = {"max_steps": 10, "max_tokens": 60000, "max_output": 2000, "max_seconds": 60}


def ai(text="", calls=(), tin=100, tout=10, finish=None):
    tcs = [{"name": n, "args": a, "id": f"call_{i}_{n}", "type": "tool_call"} for i, (n, a) in enumerate(calls)]
    return AIMessage(content=text, tool_calls=tcs,
                     usage_metadata={"input_tokens": tin, "output_tokens": tout, "total_tokens": tin + tout},
                     response_metadata={"finish_reason": finish or ("tool_calls" if tcs else "stop")})


class Scripted:
    """Stands in for ChatOpenAI: returns the next scripted message, records what it was sent."""
    def __init__(self, *replies):
        self.replies, self.seen = list(replies), []

    def bind_tools(self, schemas):
        self.schemas = schemas
        return self

    def invoke(self, messages):
        self.seen.append(list(messages))
        return self.replies.pop(0)


def run(llm, task, actions=False, saver=None, thread="t"):
    g = ga.build_graph(llm, ga.build_toolset(actions), SETTINGS, saver or InMemorySaver())
    cfg = {"configurable": {"thread_id": thread}, "recursion_limit": 50}
    g.invoke(ga.initial_state(task), cfg)
    return g, cfg


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        ga.OUTBOX = Path(self.tmp.name) / "outbox" / "sent.jsonl"

    def tearDown(self):
        self.tmp.cleanup()

    def test_1_read_only_task_uses_lab3_tools_and_answers(self):
        llm = Scripted(ai(calls=[("sql_query", {"query": "SELECT COUNT(*) FROM customers"})]), ai("There are 12 customers."))
        g, cfg = run(llm, "How many customers?")
        v = g.get_state(cfg).values
        s = ga.summary_of(v, (1.0, 2.0), 0)
        self.assertEqual(s["stop"], "final")
        self.assertEqual(s["answer"], "There are 12 customers.")
        self.assertEqual((s["steps"], s["tool_calls"], s["tool_errors"]), (2, 1, 0))
        self.assertEqual((s["tokens_in"], s["tokens_out"]), (200, 20))
        self.assertIn("12", s["observed"])                       # the tool result really came back
        self.assertNotIn("send_email", [t["function"]["name"] for t in llm.schemas])   # Part A: no action tool

    def test_2_lab3_guards_still_apply(self):
        q = {"query": "SELECT 1"}
        llm = Scripted(ai(calls=[("sql_query", q)]), ai(calls=[("sql_query", q)]), ai("done"))
        g, cfg = run(llm, "x")
        tool_msgs = [m for m in g.get_state(cfg).values["messages"] if isinstance(m, ToolMessage)]
        self.assertIn("already made this exact call", tool_msgs[1].content)   # repeated-call guard from Lab 3
        llm = Scripted(ai(calls=[("sql_query", {"query": "DELETE FROM orders"})]), ai("I cannot."))
        g, cfg = run(llm, "x")
        self.assertTrue(g.get_state(cfg).values["messages"][-2].content.startswith("ERROR"))  # read-only layers

    def test_3_step_and_budget_guards(self):
        loop = [ai(calls=[("calculator", {"expression": f"{i}+1"})]) for i in range(20)]
        g, cfg = run(Scripted(*loop), "x")
        v = g.get_state(cfg).values
        self.assertEqual((v["stop"], v["steps"]), ("max_steps", 10))
        g, cfg = run(Scripted(ai(calls=[("calculator", {"expression": "1+1"})], tin=70000)), "x")
        self.assertEqual(g.get_state(cfg).values["stop"], "budget")

    def test_4_send_email_pauses_and_approve_sends(self):
        llm = Scripted(ai(calls=[("send_email", {"to": "a@example.com", "subject": "s", "body": "b"})]), ai("Sent."))
        g, cfg = run(llm, "email it", actions=True)
        snap = g.get_state(cfg)
        self.assertEqual(snap.next, ("approve",))
        self.assertEqual(snap.interrupts[0].value["actions"][0]["args"]["to"], "a@example.com")
        self.assertFalse(ga.OUTBOX.exists())                      # nothing happened yet
        g.invoke(Command(resume={"approve": True}), cfg)
        self.assertEqual(g.get_state(cfg).values["stop"], "final")
        self.assertEqual(json.loads(ga.OUTBOX.read_text())["to"], "a@example.com")

    def test_5_reject_never_runs_the_tool_and_tells_the_model(self):
        llm = Scripted(ai(calls=[("send_email", {"to": "a@example.com", "subject": "s", "body": "b"})]), ai("Not sent."))
        g, cfg = run(llm, "email it", actions=True)
        g.invoke(Command(resume={"approve": False, "reason": "wrong recipient"}), cfg)
        self.assertFalse(ga.OUTBOX.exists())
        last_tool = [m for m in g.get_state(cfg).values["messages"] if isinstance(m, ToolMessage)][-1]
        self.assertIn("rejected this action (wrong recipient)", last_tool.content)
        self.assertIn("rejected", llm.seen[-1][-1].content)       # the model saw the rejection

    def test_6_pause_survives_a_restart(self):
        db = str(Path(self.tmp.name) / "cp.db")
        call = ai(calls=[("sql_query", {"query": "SELECT COUNT(*) FROM customers"}),
                         ("send_email", {"to": "a@example.com", "subject": "count", "body": "12"})])
        with SqliteSaver.from_conn_string(db) as saver:           # "process 1"
            g, cfg = run(Scripted(call), "count and email", actions=True, saver=saver, thread="d")
            self.assertEqual(g.get_state(cfg).next, ("approve",))
        with SqliteSaver.from_conn_string(db) as saver:           # "process 2": new graph, new model object
            g = ga.build_graph(Scripted(ai("Done.")), ga.build_toolset(True), SETTINGS, saver)
            g.invoke(Command(resume={"approve": True}), cfg)
            v = g.get_state(cfg).values
            self.assertEqual((v["stop"], v["tool_calls"]), ("final", 2))
            self.assertGreater(len(list(g.get_state_history(cfg))), 3)
        self.assertTrue(ga.OUTBOX.exists())


# ------------------------------------------------------------------ 7. the real CLI against a fake OpenAI server
SCRIPT = [
    {"tool_calls": [{"id": "c1", "type": "function", "function": {"name": "http_get", "arguments": json.dumps({"url": "/api/customers/2/tickets"})}}]},
    {"tool_calls": [{"id": "c2", "type": "function", "function": {"name": "send_email", "arguments": json.dumps(
        {"to": "support-lead@example.com", "subject": "Open tickets, customer 2", "body": "T-102, T-103"})}}]},
    {"content": "Email sent: T-102 and T-103 are open."},
]


class FakeOpenAI(BaseHTTPRequestHandler):
    n = 0

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        msg = {"role": "assistant", "content": None, **SCRIPT[FakeOpenAI.n]}
        finish = "tool_calls" if "tool_calls" in msg else "stop"
        FakeOpenAI.n += 1
        body = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                           "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                           "usage": {"prompt_tokens": 500, "completion_tokens": 20, "total_tokens": 520}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass


class CliTest(unittest.TestCase):
    def test_7_two_processes(self):
        srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeOpenAI)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        work = Path(tempfile.mkdtemp())
        for f in ("graph_agent.py", "agent.py", "tools.py", "fixtures.py"):
            (work / f).write_text((HERE / f).read_text())
        (work / "sandbox").mkdir()
        env = {**os.environ, "HOSTED_BASE_URL": f"http://127.0.0.1:{srv.server_address[1]}/v1", "HOSTED_API_KEY": "x",
               "HOSTED_MODEL": "fake", "HOSTED_PRICE_IN": "1", "HOSTED_PRICE_OUT": "2", "FIXTURE_PORT": "0"}
        cli = lambda *args: subprocess.run([sys.executable, "graph_agent.py", *args], cwd=work, env=env,
                                           capture_output=True, text=True, timeout=60)
        p1 = cli("Email support-lead@example.com the open tickets of customer 2", "--thread", "demo1")
        self.assertEqual(p1.returncode, 0, p1.stderr)
        self.assertIn("PAUSED", p1.stdout)
        self.assertFalse((work / "outbox").exists())
        p2 = cli("--resume", "demo1", "--approve")                # a different process
        self.assertEqual(p2.returncode, 0, p2.stderr)
        self.assertIn("-> final", p2.stdout)
        self.assertIn("T-102", (work / "outbox" / "sent.jsonl").read_text())
        h = cli("--history", "demo1")
        self.assertIn("next=['END']", h.stdout)
        self.assertNotEqual(cli("--resume", "demo1", "--approve").returncode, 0)   # nothing left to approve
        srv.shutdown(); srv.server_close()


if __name__ == "__main__":
    unittest.main()
