#!/usr/bin/env python3
"""Lab 5 Part A: measure retrieval before you blame the model. Six pipelines, 20 questions, $0.

    uv run retrieval_eval.py                                  # all six pipelines (first run downloads ~150 MB of models)
    uv run retrieval_eval.py --misses hybrid                  # which questions a pipeline gets wrong, and what it returned
    uv run retrieval_eval.py --ask "What does PAY-4471 mean?" --config hybrid+rerank
    uv run retrieval_eval.py --embedder ollama                # if Hugging Face downloads are blocked (no reranker then)
    uv run retrieval_eval.py --reranker llm --only hybrid+rerank   # optional: the hosted model as reranker (costs cents)

A question is a HIT at k when a chunk of one of its gold documents is among the top k chunks, the
ones a classic RAG prompt would contain. 'all@5' asks for EVERY gold document among the top 5
chunks: the bar a multi-hop question has to clear when you retrieve only once.
"""
import argparse, csv, json, sys, time
from pathlib import Path

from retrieval import Index, doc_ranking, load_corpus, make_embedder, make_reranker

HERE = Path(__file__).parent
CURRENT = {"status": "current"}
CONFIGS = {   # name: (chunking, mode, rerank?, metadata filter)
    "bm25":                 ("section", "bm25",   False, None),
    "dense-fixed":          ("fixed",   "dense",  False, None),
    "dense":                ("section", "dense",  False, None),
    "hybrid":               ("section", "hybrid", False, None),
    "hybrid+rerank":        ("section", "hybrid", True,  None),
    "hybrid+rerank+filter": ("section", "hybrid", True,  CURRENT),
}
KINDS = ["paraphrase", "identifier", "near-duplicate", "superseded", "multi-hop"]


def first_gold_rank(chunk_docs: list[str], gold: list[str]) -> int | None:
    return next((r for r, d in enumerate(chunk_docs, 1) if d in gold), None)


def evaluate(index_for, questions, configs, reranker, k=5, pool=20, depth=10) -> list[dict]:
    """Ranks are CHUNK positions: what matters is what the model would see in its top k chunks."""
    rows = []
    for name in configs:
        chunking, mode, rerank, where = CONFIGS[name]
        ix = index_for(chunking)
        for q in questions:
            t0 = time.perf_counter()
            hits = ix.search(q["question"], mode=mode, k=depth, where=where,
                             reranker=reranker if rerank else None, pool=pool)
            ms = (time.perf_counter() - t0) * 1000
            chunk_docs = [h.chunk.doc_id for h in hits]
            r = first_gold_rank(chunk_docs, q["gold"])
            rows.append({"config": name, "id": q["id"], "kind": q["kind"], "first_gold_rank": r or "",
                         "hit1": int(r == 1), "hit5": int(r is not None and r <= k), "rr": 1 / r if r else 0.0,
                         "all5": int(all(g in chunk_docs[:k] for g in q["gold"])), "ms": round(ms, 1),
                         "top3": " ".join(doc_ranking(hits[:k])[:3])})
    return rows


def report(rows, configs) -> None:
    def avg(rs, key):
        return sum(r[key] for r in rs) / len(rs) if rs else 0.0

    print(f"\n{'pipeline':<22}{'hit@1':>7}{'hit@5':>7}{'MRR':>7}{'all@5':>7}{'ms/q':>8}")
    for c in configs:
        rs = [r for r in rows if r["config"] == c]
        print(f"{c:<22}{avg(rs, 'hit1'):>7.0%}{avg(rs, 'hit5'):>7.0%}{avg(rs, 'rr'):>7.2f}{avg(rs, 'all5'):>7.0%}{avg(rs, 'ms'):>8.0f}")

    print(f"\nhit@1 by question kind (number of questions in brackets); multi-hop shows all@5")
    counts = {k: sum(1 for r in rows if r["config"] == configs[0] and r["kind"] == k) for k in KINDS}
    print(f"{'pipeline':<22}" + "".join(f"{f'{k[:10]} ({counts[k]})':>16}" for k in KINDS))
    for c in configs:
        cells = []
        for k in KINDS:
            rs = [r for r in rows if r["config"] == c and r["kind"] == k]
            cells.append(f"{avg(rs, 'all5' if k == 'multi-hop' else 'hit1'):>16.0%}")
        print(f"{c:<22}" + "".join(cells))
    print("\nOne question = 5 to 25 percentage points in a column. Read the pattern, not the decimals.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(HERE / "questions.json"))
    ap.add_argument("--embedder", default=None, help="fastembed (default) | ollama | hashing (tests only)")
    ap.add_argument("--reranker", default="cross", help="cross (default) | llm | none")
    ap.add_argument("--only", help="comma-separated pipelines (default: all)")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--pool", type=int, default=20, help="candidates passed to the reranker")
    ap.add_argument("--misses", metavar="PIPELINE", help="list the questions this pipeline misses at rank 1")
    ap.add_argument("--ask", metavar="QUESTION", help="show the top chunks for one question")
    ap.add_argument("--config", default="hybrid+rerank", help="pipeline used by --ask")
    a = ap.parse_args()

    configs = [c.strip() for c in a.only.split(",")] if a.only else list(CONFIGS)
    for c in configs + [a.config] + ([a.misses] if a.misses else []):
        if c not in CONFIGS:
            sys.exit(f"Unknown pipeline '{c}'. Choose from: {', '.join(CONFIGS)}")
    if a.misses:
        configs = [a.misses]
    elif a.ask:
        configs = [a.config]

    needs_rerank = any(CONFIGS[c][2] for c in configs)
    embedder = make_embedder(a.embedder)
    reranker = make_reranker(a.reranker) if needs_rerank else None
    if needs_rerank and reranker is None:
        print("Reranker 'none': the +rerank pipelines will equal their base pipeline.")
    docs, cache = load_corpus(), {}

    def index_for(chunking):
        if chunking not in cache:
            t0 = time.time()
            cache[chunking] = Index(docs, chunking=chunking, embedder=embedder)
            print(f"Indexed {len(cache[chunking].chunks)} '{chunking}' chunks from {len(docs)} documents "
                  f"with {embedder.name} in {time.time() - t0:.1f}s")
        return cache[chunking]

    if a.ask:
        chunking, mode, rerank, where = CONFIGS[a.config]
        hits = index_for(chunking).search(a.ask, mode=mode, k=a.k, where=where,
                                          reranker=reranker if rerank else None, pool=a.pool)
        for i, h in enumerate(hits, 1):
            print(f"\n#{i}  [{h.chunk.doc_id}] {h.chunk.section}  score={h.score:.3f}  status={h.chunk.meta.get('status')}")
            print("    " + h.chunk.text.replace("\n", "\n    ")[:600])
        return

    with open(a.questions) as f:
        questions = json.load(f)
    rows = evaluate(index_for, questions, configs, reranker, k=a.k, pool=a.pool)

    if a.misses:
        miss = [r for r in rows if not r["hit1"]]
        print(f"\n{a.misses}: {len(miss)} of {len(questions)} questions without a gold chunk at rank 1")
        for r in miss:
            q = next(q for q in questions if q["id"] == r["id"])
            print(f"\n{r['id']} [{r['kind']}] {q['question']}\n   gold: {', '.join(q['gold'])}  "
                  f"first gold at rank: {r['first_gold_rank'] or 'not in top 10 chunks'}\n   top 5 chunks came from: {r['top3']}")
        return

    report(rows, configs)
    out = HERE / f"results-retrieval-{embedder.name}.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"Per-question ranks saved to {out.name}")
    if getattr(reranker, "cost", None) is not None and needs_rerank:
        print(f"LLM reranker: {reranker.tokens_in}+{reranker.tokens_out} tokens, ${reranker.cost:.5f}")


if __name__ == "__main__":
    main()
