<p align="center">
  <img src="docs/banner.svg" alt="askbox — Drop-in hybrid-retrieval RAG." width="100%"/>
</p>

# askbox

**RAG without the religion.** Three lines. One file. Zero infrastructure.

No vector DB. No LangChain. No LlamaIndex. No Pinecone. No PgVector. No Docker. No cloud account.

Just a folder and a question.

```python
from askbox import Box

box = Box.from_path("./my_docs")
print(box.ask("What does the IP clause say?").text)
```

That's it. That's the library.

---

## Why askbox exists

You wanted to add "ask my documents" to your app. So you opened the LangChain docs. Two hours later you have a `Chroma` instance, a `RecursiveCharacterTextSplitter`, a `HuggingFaceEmbeddings`, a `RetrievalQA` chain, a `PromptTemplate`, and 47 imports. You still don't have an answer.

`askbox` is the opposite of that. One class. One file on disk. One question.

## Install

```bash
pip install askbox                  # core only — works with HashEmbedder
pip install "askbox[embed]"         # + sentence-transformers (recommended)
pip install "askbox[llm]"           # + anthropic/openai for synthesis
pip install "askbox[pdf]"           # + pypdf for PDF loading
pip install "askbox[all]"           # everything
```

## The 3-line demo

```python
from askbox import Box

box = Box.from_path("./my_docs")
print(box.ask("What does the IP clause say?").text)
```

## A slightly longer demo with citations

```python
from askbox import Box

box = Box.from_path("./contracts/")
answer = box.ask("What's our liability cap?")

print(answer.text)
for hit in answer.citations:
    print(f"  - {hit.source} (score={hit.score:.3f})")
    print(f"    {hit.chunk.text[:120]}...")
```

## Persist & reload

```python
box.save("contracts.askbox")     # one file. that's the whole index.
box2 = Box.load("contracts.askbox")
```

## What about hybrid search?

Yes. Every query runs both:

- **Vector search** — cosine similarity over chunk embeddings
- **BM25** — classic lexical scoring (`rank_bm25`)

Results are fused with **Reciprocal Rank Fusion** (RRF, k=60). Tune the blend with `alpha`:

```python
box.search("indemnification", alpha=0.0)   # pure BM25
box.search("indemnification", alpha=1.0)   # pure vector
box.search("indemnification", alpha=0.5)   # balanced (default)
```

## What about citations?

Every `Answer` carries the `Hit` objects it was built from:

```python
answer = box.ask("...")
answer.text         # str
answer.citations    # list[Hit] — chunk, source, score
answer.model        # which LLM, or None
```

## What if I want cloud embeddings instead?

```python
from askbox import Box
from askbox.embedders import OpenAIEmbedder

box = Box.from_path("./docs", embedder=OpenAIEmbedder(model="text-embedding-3-small"))
```

## What if I have no API keys at all?

`askbox` still works. `box.search()` returns ranked chunks with citations. `box.ask()` will return `"<no LLM configured>"` plus the same citations.

## CLI

```bash
askbox add ./docs --to mybox.askbox
askbox ask "What's our refund policy?" --db mybox.askbox
askbox search "refund" --db mybox.askbox --top-k 10
askbox list --db mybox.askbox
askbox clear --db mybox.askbox
```

## How it compares

| Feature | askbox | LangChain | LlamaIndex | Chroma | PgVector |
|---|---|---|---|---|---|
| Lines to first answer | **3** | ~30 | ~20 | ~15 | ~50 |
| External services | **0** | varies | varies | server | Postgres |
| Storage | **1 sqlite file** | varies | varies | duckdb dir | Postgres |
| Hybrid search built-in | **yes** | bring your own | yes | no | manual |
| Citations | **always on** | optional | yes | no | manual |
| Works without LLM | **yes** | no | partly | yes | yes |
| Direct dependencies | **2** | 30+ | 30+ | ~10 | ~5 |

## Roadmap

- Incremental indexing (mtime-based skip)
- Async loaders for large corpora
- Semantic chunking
- Multi-modal (images, audio transcripts)
- Reranker plugin (Cohere, BGE, ColBERT)
- `box.serve()` — one-command local HTTP API

## License

MIT (c) 2026 thechifura and askbox contributors.
