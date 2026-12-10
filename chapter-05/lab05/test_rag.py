"""Offline tests for Lab 5. No model downloads, no API key:  uv run python -m unittest test_rag

They use the 'hashing' embedder (not semantic, just for plumbing) and a fake OpenAI-compatible server.
1-4 check the data: every question and task is answerable from the corpus. 5-12 check retrieval
mechanics and the tools. 13-14 run the real rag_agent.py command line in both modes against the fake server.
"""
import csv, json, os, shutil, subprocess, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import agent
import retrieval as rt
import retrieval_eval as ev
from rag_agent import Retriever, build_toolset

HERE = Path(__file__).parent
DOCS = rt.load_corpus()
BYID = {d.id: d for d in DOCS}


class DataTests(unittest.TestCase):
    def test_1_corpus_is_well_formed(self):
        self.assertEqual(len(DOCS), 24)
        self.assertEqual({d.meta["status"] for d in DOCS}, {"current", "superseded"})
        for d in DOCS:
            chunks = rt.chunk_sections(d)
            self.assertTrue(chunks, d.id)
            self.assertTrue(all(c.text.startswith(d.title + " > ") for c in chunks), d.id)

    def test_2_every_question_is_answerable_from_its_gold_documents(self):
        qs = json.loads((HERE / "questions.json").read_text())
        self.assertEqual(len(qs), 20)
        self.assertEqual(len({q["id"] for q in qs}), 20)
        for q in qs:
            self.assertIn(q["kind"], ev.KINDS)
            gold_text = " ".join(BYID[g].body for g in q["gold"]).lower()     # KeyError = unknown gold doc
            for a in q["answer"]:
                self.assertIn(a.lower(), gold_text, f"{q['id']}: '{a}' not in its gold documents")
            if q["kind"] == "multi-hop":
                self.assertGreaterEqual(len(q["gold"]), 2, q["id"])

    def test_3_superseded_questions_have_a_conflicting_old_document(self):
        qs = [q for q in json.loads((HERE / "questions.json").read_text()) if q["kind"] == "superseded"]
        for q in qs:
            stem = q["gold"][0].rsplit("-v", 1)[0]
            self.assertEqual(BYID[f"{stem}-v1"].meta["status"], "superseded")
            self.assertEqual(BYID[q["gold"][0]].meta["status"], "current")

    def test_4_rag_tasks_point_at_real_documents_and_answers(self):
        corpus = " ".join(d.body.lower() for d in DOCS)
        for t in json.loads((HERE / "rag_tasks.json").read_text()):
            for s in t.get("expect", []):
                if s in BYID:
                    continue
                self.assertIn(s.lower(), corpus, f"{t['id']}: '{s}' appears nowhere in the corpus")


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ix = rt.Index(DOCS, "section", rt.HashingEmbedder())

    def test_5_tokenizer_keeps_identifiers_and_their_parts(self):
        toks = rt.tokenize("Default of payments.retry.maxBackoffMs and PAY-4471?")
        for t in ("payments.retry.maxbackoffms", "maxbackoffms", "pay-4471", "4471"):
            self.assertIn(t, toks)
        self.assertNotIn("of", toks)

    def test_6_bm25_finds_an_exact_code(self):
        hits = self.ix.search("PAY-4472", mode="bm25", k=3)
        self.assertEqual(hits[0].chunk.doc_id, "error-codes-payments")
        self.assertIn("PAY-4472", hits[0].chunk.text)

    def test_7_metadata_filter_hides_superseded_documents(self):
        q = "How many GPUs can my team use on the shared cluster?"
        unfiltered = {h.chunk.doc_id for h in self.ix.search(q, k=10)}
        filtered = {h.chunk.doc_id for h in self.ix.search(q, k=10, where={"status": "current"})}
        self.assertIn("gpu-quota-policy-v1", unfiltered)
        self.assertNotIn("gpu-quota-policy-v1", filtered)
        self.assertIn("gpu-quota-policy-v2", filtered)

    def test_8_rrf_rewards_agreement(self):
        fused = rt.rrf([[1, 2, 3], [2, 4]])
        self.assertEqual(max(fused, key=fused.get), 2)
        self.assertAlmostEqual(fused[2], 1 / 62 + 1 / 61)

    def test_9_reranker_reorders_only_the_pool(self):
        class Prefers:
            name, calls = "fake", []
            def score(self, query, texts):
                self.calls.append(len(texts))
                return [1.0 if "fx-feeder" in t and "escalate" in t.lower() else 0.0 for t in texts]
        r = Prefers()
        hits = self.ix.search("restart runbook declaring recovery", k=3, reranker=r, pool=12)
        self.assertEqual(r.calls, [12])
        self.assertEqual(hits[0].chunk.doc_id, "runbook-restart-fx-feeder")

    def test_10_llm_ranking_parser_is_defensive(self):
        s = rt.parse_llm_ranking('Sure: {"ranking": [2, 0, 9, 2]}', 4)
        self.assertEqual(sorted(range(4), key=lambda i: -s[i]), [2, 0, 1, 3])     # 9 ignored, 2 once
        s = rt.parse_llm_ranking("I cannot rank these.", 3)
        self.assertEqual(sorted(range(3), key=lambda i: -s[i]), [0, 1, 2])        # garbage: keep order

    def test_11_fixed_chunks_and_evaluation_rows(self):
        for d in DOCS:
            self.assertTrue(all(len(c.text) <= 300 for c in rt.chunk_fixed(d)))
        qs = json.loads((HERE / "questions.json").read_text())[:3]
        cache = {"section": self.ix, "fixed": rt.Index(DOCS, "fixed", rt.HashingEmbedder())}
        rows = ev.evaluate(cache.get, qs, ["bm25", "dense-fixed", "hybrid"], None)
        self.assertEqual(len(rows), 9)
        self.assertTrue(all(r["hit5"] >= r["hit1"] and r["hit5"] >= r["all5"] for r in rows))

    def test_12_read_doc_errors_are_actionable(self):
        r = Retriever.__new__(Retriever)
        r.index, r.reranker, r.where, r.k, r.queries = self.ix, None, None, 5, 0
        ts = build_toolset(r)
        call = lambda name, args: type("C", (), {"function": type("F", (), {"name": name, "arguments": json.dumps(args)})})
        self.assertIn("Backup and restore", agent.execute(call("read_doc", {"doc_id": "[backup-policy]"}), set(), ts))
        err = agent.execute(call("read_doc", {"doc_id": "../.env"}), set(), ts)
        self.assertTrue(err.startswith("ERROR: KeyError"), err)
        self.assertIn("[error-codes-payments]", agent.execute(call("search_docs", {"query": "PAY-4471"}), set(), ts))


# ------------------------------------------------------------------ the command line, against a fake model
def fake_server(script):
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            H.requests.append(body)
            msg = {"role": "assistant", "content": None, **script.pop(0)}
            finish = "tool_calls" if "tool_calls" in msg else "stop"
            out = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "fake",
                              "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                              "usage": {"prompt_tokens": 800, "completion_tokens": 30, "total_tokens": 830}}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)

        def log_message(self, *a):
            pass
    H.requests = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, H


def tool_call(i, name, args):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class CliTests(unittest.TestCase):
    def run_cli(self, script, *args):
        srv, handler = fake_server(script)
        work = Path(tempfile.mkdtemp())
        for f in ("agent.py", "tools.py", "fixtures.py", "retrieval.py", "rag_agent.py", "rag_tasks.json"):
            shutil.copy(HERE / f, work / f)
        shutil.copytree(HERE / "corpus", work / "corpus")
        env = {**os.environ, "HOSTED_BASE_URL": f"http://127.0.0.1:{srv.server_address[1]}/v1", "HOSTED_API_KEY": "x",
               "HOSTED_MODEL": "fake", "HOSTED_PRICE_IN": "1", "HOSTED_PRICE_OUT": "2"}
        p = subprocess.run([sys.executable, "rag_agent.py", *args, "--tasks", "rag_tasks.json", "--only", "pay4471-channel",
                            "--embedder", "hashing", "--reranker", "none"], cwd=work, env=env,
                           capture_output=True, text=True, timeout=120)
        srv.shutdown(); srv.server_close()
        self.assertEqual(p.returncode, 0, p.stderr)
        with next(work.glob("results-rag-*.csv")).open() as f:
            rows = list(csv.DictReader(f))
        shutil.rmtree(work)
        return p, rows, handler.requests

    def test_13_agentic_mode_searches_twice_and_cites(self):
        script = [{"tool_calls": [tool_call(1, "search_docs", {"query": "PAY-4471"})]},
                  {"tool_calls": [tool_call(2, "search_docs", {"query": "ledger-sync owner on-call channel"})]},
                  {"content": "ledger-sync raises it [error-codes-payments]; its team uses #core-ledger-oncall [service-catalogue-ledger]."}]
        p, rows, reqs = self.run_cli(script, "--mode", "agentic")
        self.assertEqual(rows[0]["verdict"], "PASS", p.stdout)
        self.assertEqual(rows[0]["tool_calls"], "2")
        self.assertIn("service-catalogue-ledger", rows[0]["docs_seen"])
        self.assertEqual([t["function"]["name"] for t in reqs[0]["tools"]], ["search_docs", "read_doc"])

    def test_14_classic_mode_is_one_call_with_context_in_the_prompt(self):
        script = [{"content": "Not found in the knowledge base."}]
        p, rows, reqs = self.run_cli(script, "--mode", "classic")
        self.assertEqual(len(reqs), 1)
        self.assertNotIn("tools", reqs[0])
        self.assertIn("[error-codes-payments]", reqs[0]["messages"][1]["content"])
        self.assertEqual((rows[0]["steps"], rows[0]["verdict"]), ("1", "FAIL"))


if __name__ == "__main__":
    unittest.main()
