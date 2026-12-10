"""Lab 5: retrieval over a small knowledge base, built from parts you can read in one sitting.

    corpus/*.md  ->  chunks  ->  BM25 (keywords) + dense embeddings (meaning)  ->  fusion  ->  optional reranker

Everything runs locally and costs nothing: BM25 is 30 lines of numpy, embeddings and the cross-encoder
reranker are small ONNX models run by fastembed on CPU. No vector database: about 100 vectors fit in a
numpy array, and the point of the lab is retrieval quality, not storage (Lesson 5.4 covers the stores).

    from retrieval import Index, load_corpus, make_embedder, make_reranker
    ix = Index(load_corpus(), chunking="section", embedder=make_embedder("fastembed"))
    ix.search("What does PAY-4472 mean?", mode="hybrid", k=5, reranker=make_reranker("cross"))
"""
import hashlib, json, os, re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")          # EMBED_MODEL, RERANK_MODEL, HF_ENDPOINT... are read before any model loads
CORPUS = HERE / os.getenv("CORPUS_DIR", "corpus")
CACHE = HERE / "data"
# fastembed's default cache is in /tmp, which many systems empty at reboot: keep the models in your home instead
MODEL_CACHE = os.getenv("FASTEMBED_CACHE_PATH", str(Path.home() / ".cache" / "fastembed"))


# ------------------------------------------------------------------ documents and chunks
@dataclass
class Doc:
    id: str
    title: str
    meta: dict
    body: str


@dataclass
class Chunk:
    id: str             # <doc id>#<n>
    doc_id: str
    title: str
    section: str
    text: str           # what gets indexed and shown to the model
    meta: dict = field(default_factory=dict)


def load_corpus(path: Path = CORPUS) -> list[Doc]:
    """Markdown files with a small front matter block (id, title, owner, updated, status)."""
    docs = []
    for p in sorted(Path(path).glob("*.md")):
        raw = p.read_text()
        m = re.match(r"---\n(.*?)\n---\n(.*)", raw, re.S)
        if not m:
            raise ValueError(f"{p.name}: missing front matter")
        meta = dict(line.split(": ", 1) for line in m.group(1).splitlines() if ": " in line)
        if meta.get("id") != p.stem:
            raise ValueError(f"{p.name}: front matter id must equal the file name")
        docs.append(Doc(meta["id"], meta["title"], meta, m.group(2).strip()))
    if not docs:
        raise FileNotFoundError(f"no .md files in {path}")
    return docs


def chunk_sections(doc: Doc) -> list[Chunk]:
    """One chunk per '## ' section, prefixed with the document title (a cheap 'contextual header').
    Without the prefix, a chunk that says 'Default 8000' does not say which service it belongs to."""
    chunks, section, lines = [], "Overview", []

    def flush():
        text = "\n".join(lines).strip()
        if text:
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, doc.title, section,
                                f"{doc.title} > {section}\n{text}", doc.meta))

    for line in doc.body.splitlines():
        if line.startswith("# "):
            continue
        if line.startswith("## "):
            flush()
            section, lines = line[3:].strip(), []
        else:
            lines.append(line)
    flush()
    return chunks


def chunk_fixed(doc: Doc, size: int = 300, overlap: int = 50) -> list[Chunk]:
    """The naive default of many tutorials: fixed character windows, no title, cut anywhere."""
    text = re.sub(r"\n{2,}", "\n", doc.body)
    chunks, start = [], 0
    while start < len(text):
        piece = text[start:start + size].strip()
        if piece:
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, doc.title, f"chars {start}-{start + size}", piece, doc.meta))
        start += size - overlap
    return chunks


CHUNKERS = {"section": chunk_sections, "fixed": chunk_fixed}


# ------------------------------------------------------------------ keyword search: BM25
_TOKEN = re.compile(r"[a-z0-9]+(?:[._\-#][a-z0-9]+)*")
_STOP = set("a an and are as at be by can do does for from has have how i if in is it its my of on or our that "
            "the their them they this to was we what when where which who why will with you your".split())


def tokenize(text: str) -> list[str]:
    """Keeps identifiers whole ('pay-4471', 'payments.retry.maxbackoffms') and also adds their parts."""
    out = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in _STOP:
            continue
        out.append(tok)
        parts = [p for p in re.split(r"[._\-#]", tok) if p and p not in _STOP]
        if len(parts) > 1:
            out += parts
    return out


class BM25:
    """Okapi BM25, the scoring behind Elasticsearch, OpenSearch and most 'full-text' or 'sparse' search."""
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b, self.docs = k1, b, docs
        self.len = np.array([len(d) for d in docs], dtype=float)
        self.avg = self.len.mean() if len(docs) else 0.0
        df: dict = {}
        for d in docs:
            for t in set(d):
                df[t] = df.get(t, 0) + 1
        n = len(docs)
        self.idf = {t: np.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.tf = [{t: d.count(t) for t in set(d)} for d in docs]

    def scores(self, query: list[str]) -> np.ndarray:
        s = np.zeros(len(self.docs))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
            for t in set(query):
                f = tf.get(t, 0)
                if f:
                    s[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return s


# ------------------------------------------------------------------ dense search: embedders
def _unit(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


def _load(cls, model_name: str):
    try:
        return cls(model_name=model_name, cache_dir=MODEL_CACHE)
    except Exception as e:  # noqa: BLE001 - turn a long download traceback into one actionable line
        raise SystemExit(f"Could not load '{model_name}' ({type(e).__name__}: {e}).\n"
                         "If your network blocks Hugging Face: set HF_ENDPOINT in .env to a company mirror, "
                         "or use --embedder ollama --reranker none (after: ollama pull nomic-embed-text).") from None


class FastEmbedder:
    """Local ONNX embedding model on CPU (no torch, no GPU). Downloads about 70 MB once."""
    def __init__(self, model: str | None = None):
        self.model_name = model or os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
        self.name = "fastembed-" + self.model_name.split("/")[-1]
        from fastembed import TextEmbedding                  # imported here so the offline tests never need it
        self.model = _load(TextEmbedding, self.model_name)

    def embed(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        it = self.model.query_embed(texts) if kind == "query" else self.model.passage_embed(texts)
        return _unit(np.array(list(it)))


class OllamaEmbedder:
    """Embeddings from your local Ollama (Lab 0), through its OpenAI-compatible endpoint.
    Use it if your network blocks the Hugging Face downloads:  ollama pull nomic-embed-text"""
    def __init__(self, model: str | None = None):
        from openai import OpenAI
        self.model_name = model or os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        self.name = "ollama-" + self.model_name.replace(":", "-")
        self.client = OpenAI(base_url=os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1"),
                             api_key=os.getenv("LOCAL_API_KEY", "ollama"))

    def embed(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        if "nomic" in self.model_name:                       # nomic models expect task prefixes
            texts = [("search_query: " if kind == "query" else "search_document: ") + t for t in texts]
        out = []
        for i in range(0, len(texts), 32):
            resp = self.client.embeddings.create(model=self.model_name, input=texts[i:i + 32])
            out += [d.embedding for d in resp.data]
        return _unit(np.array(out))


class HashingEmbedder:
    """NOT a semantic model: hashed character trigrams. Used by the offline tests only, so they run
    without downloads. If your results table says 'hashing', you are not measuring real embeddings."""
    name = "hashing"

    def __init__(self, dim: int = 512):
        self.dim = dim

    def embed(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                padded = f"#{tok}#"
                for j in range(len(padded) - 2):
                    h = int(hashlib.md5(padded[j:j + 3].encode()).hexdigest()[:8], 16)
                    m[i, h % self.dim] += 1.0
        return _unit(m)


def make_embedder(name: str | None = None):
    name = name or os.getenv("EMBEDDER", "fastembed")
    if name == "fastembed":
        return FastEmbedder()
    if name == "ollama":
        return OllamaEmbedder()
    if name == "hashing":
        return HashingEmbedder()
    raise ValueError(f"unknown embedder '{name}': use fastembed, ollama or hashing")


# ------------------------------------------------------------------ rerankers
class CrossEncoderReranker:
    """Reads query and passage TOGETHER and scores the pair: slower than a vector lookup, much sharper.
    That is why it only sees the top candidates (the 'pool'), never the whole collection."""
    def __init__(self, model: str | None = None):
        self.model_name = model or os.getenv("RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
        self.name = "cross-" + self.model_name.split("/")[-1]
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.model = _load(TextCrossEncoder, self.model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self.model.rerank(query, texts)]


class LLMReranker:
    """Asks the hosted chat model to order the candidates. No download, but it costs tokens and
    latency on EVERY query, and it is one more model call that can fail. Optional comparison only."""
    name = "llm"

    def __init__(self, profile: str = "hosted"):
        import agent                                          # Lab 3 plumbing: .env profiles and prices
        self.cfg = agent.load_profile(profile)
        self.tokens_in = self.tokens_out = 0

    def score(self, query: str, texts: list[str]) -> list[float]:
        listing = "\n\n".join(f"[{i}] {t[:500]}" for i, t in enumerate(texts))
        prompt = (f"Question: {query}\n\nPassages:\n{listing}\n\nRank the passages by how well they answer the "
                  'question. Reply with JSON only, like {"ranking": [3, 0, 7]}, best first, at most 10 numbers.')
        resp = self.cfg["client"].chat.completions.create(model=self.cfg["model"], max_tokens=300,
                                                          messages=[{"role": "user", "content": prompt}])
        if resp.usage:
            self.tokens_in += resp.usage.prompt_tokens
            self.tokens_out += resp.usage.completion_tokens
        return parse_llm_ranking(resp.choices[0].message.content or "", len(texts))

    @property
    def cost(self) -> float:
        return (self.tokens_in * self.cfg["price_in"] + self.tokens_out * self.cfg["price_out"]) / 1e6


def parse_llm_ranking(reply: str, n: int) -> list[float]:
    """Ranked positions get high scores; anything the model left out keeps its original order below them."""
    order = []
    m = re.search(r"\{.*\}", reply, re.S)
    try:
        order = [int(i) for i in json.loads(m.group(0))["ranking"]] if m else []
    except (ValueError, KeyError, TypeError):
        order = []
    order = [i for i in dict.fromkeys(order) if 0 <= i < n]
    scores = [-(1000 + i) for i in range(n)]                 # unranked: keep first-stage order
    for pos, i in enumerate(order):
        scores[i] = -pos
    return [float(s) for s in scores]


def make_reranker(name: str | None):
    if name in (None, "", "none"):
        return None
    if name == "cross":
        return CrossEncoderReranker()
    if name == "llm":
        return LLMReranker()
    raise ValueError(f"unknown reranker '{name}': use cross, llm or none")


# ------------------------------------------------------------------ the index
@dataclass
class Hit:
    chunk: Chunk
    score: float


def rrf(rankings: list[list[int]], k: int = 60) -> dict:
    """Reciprocal Rank Fusion: score = sum of 1/(k + rank). Uses ranks only, so BM25 scores and
    cosine similarities never have to be put on the same scale."""
    fused: dict = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, start=1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (k + rank)
    return fused


class Index:
    def __init__(self, docs: list[Doc], chunking: str = "section", embedder=None):
        if chunking not in CHUNKERS:
            raise ValueError(f"unknown chunking '{chunking}': use {', '.join(CHUNKERS)}")
        self.docs = {d.id: d for d in docs}
        self.chunking = chunking
        self.chunks = [c for d in docs for c in CHUNKERS[chunking](d)]
        self.bm25 = BM25([tokenize(c.text) for c in self.chunks])
        self.embedder = embedder
        self.vectors = self._embed_all() if embedder else None

    def _embed_all(self) -> np.ndarray:
        texts = [c.text for c in self.chunks]
        digest = hashlib.sha1(json.dumps(texts).encode()).hexdigest()[:12]
        path = CACHE / f"emb-{self.embedder.name}-{self.chunking}-{digest}.npy"
        if path.exists():
            return np.load(path)
        vecs = self.embedder.embed(texts, "passage")
        CACHE.mkdir(exist_ok=True)
        np.save(path, vecs)
        return vecs

    def allowed(self, where: dict | None) -> list[int]:
        """Metadata pre-filter: only chunks whose document matches every key=value in `where`."""
        return [i for i, c in enumerate(self.chunks) if not where or all(c.meta.get(k) == v for k, v in where.items())]

    def search(self, query: str, mode: str = "hybrid", k: int = 5, where: dict | None = None,
               reranker=None, pool: int = 20) -> list[Hit]:
        ids = self.allowed(where)
        if not ids:
            return []
        rankings, scores = [], {}
        if mode in ("bm25", "hybrid"):
            s = self.bm25.scores(tokenize(query))[ids]
            order = [ids[j] for j in np.argsort(-s, kind="stable") if s[j] > 0]   # no shared word, no hit
            rankings.append(order)
            scores.update({ids[j]: float(s[j]) for j in range(len(ids))})
        if mode in ("dense", "hybrid"):
            if self.vectors is None:
                raise ValueError("dense search needs an embedder")
            q = self.embedder.embed([query], "query")[0]
            s = self.vectors[ids] @ q
            rankings.append([ids[j] for j in np.argsort(-s, kind="stable")])
            scores.update({ids[j]: float(s[j]) for j in range(len(ids))})
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError(f"unknown mode '{mode}': use bm25, dense or hybrid")
        if mode == "hybrid":
            scores = rrf(rankings)
            ranked = sorted(scores, key=lambda i: -scores[i])
        else:
            ranked = rankings[0]
        if reranker is not None:
            cand = ranked[:pool]
            rs = reranker.score(query, [self.chunks[i].text for i in cand])
            order = sorted(range(len(cand)), key=lambda j: -rs[j])
            ranked, scores = [cand[j] for j in order], {cand[j]: rs[j] for j in range(len(cand))}
        return [Hit(self.chunks[i], scores[i]) for i in ranked[:k]]

    def doc_text(self, doc_id: str, limit: int = 4000) -> str:
        d = self.docs.get(doc_id)
        if d is None:
            raise KeyError(f"unknown doc id '{doc_id}'. Use an id exactly as shown in search results, without brackets.")
        head = f"[{d.id}] {d.title} (status: {d.meta.get('status')}, updated: {d.meta.get('updated')})\n"
        return (head + d.body)[:limit]


def doc_ranking(hits: list[Hit]) -> list[str]:
    """Chunk hits -> document ids in order of first appearance (what the evaluation scores)."""
    return list(dict.fromkeys(h.chunk.doc_id for h in hits))


def format_hits(hits: list[Hit], limit: int = 700) -> str:
    """What the model sees: id, title, freshness metadata, then the text. The metadata is what lets
    a model prefer the current policy over the superseded one."""
    if not hits:
        return "No results."
    return "\n\n".join(f"[{h.chunk.doc_id}] {h.chunk.title} (status: {h.chunk.meta.get('status')}, "
                       f"updated: {h.chunk.meta.get('updated')})\n{h.chunk.text[:limit]}" for h in hits)
