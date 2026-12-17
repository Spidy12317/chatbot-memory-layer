# Memory Layer

A conversation memory service for chatbots. It stores turns per topic and session, extracts durable
memories (facts, decisions, preferences, open questions, episodes) with Claude in a background worker,
keeps a rolling topic digest, and returns a token-budgeted context pack for each new message.
Clean Architecture: `app/domain`, `app/application` (use cases + ports), `app/adapters`, `app/infrastructure`.
Storage is in-memory (data is lost on restart).

## Run

```
.venv/bin/pip install -e '.[embed,dev]'
API_KEYS=dev=local uvicorn app.infrastructure.main:app
```

Claude access: run `ant auth login`, or set `ANTHROPIC_API_KEY`.

## Using Gemini

Set `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=<key>` and optionally `GEMINI_MODEL` (default `gemini-3.5-flash-lite`),
as environment variables or in a `.env` file in the project root (see `.env.example`). The default provider is `claude`.

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `API_KEYS` | required | `key=tenant,key2=tenant2` |
| `OPERATOR_KEYS` | empty | comma list; may read `/v1/retrievals/{id}` |
| `EXTRACTION_MODEL`, `DIGEST_MODEL` | `claude-opus-5-5` | Claude models |
| `DIGEST_MAX_TOKENS` | 500 | |
| `EMBED_MODEL` / `EMBED_ENABLED` | `BAAI/bge-small-en-v1.5` / true | local embeddings (needs `fastembed`) |
| `EXTRACT_EVERY_N_TURNS` | 8 | extraction trigger |
| `SESSION_IDLE_MINUTES` | 30 | idle sessions are closed and extracted |
| `CACHE_MAX_ENTRIES`, `CACHE_TTL_SECONDS` | 10000, 60 | |
| `WORKER_ENABLED`, `WORKER_POLL_SECONDS` | true, 0.5 | background worker |

## Walkthrough

Every call except `/healthz` sends `X-API-Key` and `X-User-Id`.

```
H='-H X-API-Key:dev -H X-User-Id:alice -H Content-Type:application/json'
curl -s $H -d '{"title":"Bike trip"}' localhost:8000/v1/topics            # -> topic_id
curl -s $H -X POST localhost:8000/v1/topics/$TOPIC/sessions               # -> session_id
curl -s $H -d '{"turns":[{"role":"user","content":"I am riding my bike to Pune"}]}' \
  localhost:8000/v1/sessions/$SESSION/turns
curl -s $H -d "{\"session_id\":\"$SESSION\",\"query\":\"how far did I go?\",\"explain\":true}" \
  localhost:8000/v1/topics/$TOPIC/context
curl -s $H localhost:8000/v1/topics/$TOPIC/digest
curl -s $H "localhost:8000/v1/topics/$TOPIC/memories?type=episode"
curl -s $H -X POST localhost:8000/v1/sessions/$SESSION/end
curl -s $H -X DELETE localhost:8000/v1/topics/$TOPIC
curl -s localhost:8000/healthz
```

Tests: `.venv/bin/pytest -q`

## Playground notebook

`notebooks/playground.ipynb` runs the memory layer in-process (no server) so you can talk to it and inspect memories, the digest and retrieval scores.

1. Install the extra: `.venv/bin/pip install -e '.[notebook]'` and register the kernel once:
   `.venv/bin/python -m ipykernel install --user --name memory-layer --display-name "Python (memory-layer)"`.
2. Open the notebook in VS Code or Jupyter and pick the "Python (memory-layer)" kernel (or the `.venv` interpreter).
3. In the Setup cell set `MODE`: `"scripted"` (default, no API key, fake extractor), `"gemini"` or `"claude"` (real LLM; keys read from the environment or `.env` in the project root).
4. Run top to bottom; use the "Your turn" cell for your own conversation. Helpers live in `notebooks/helpers.py`.

## Chat in the terminal

`.venv/bin/python -m playground.chat_cli [--responder auto|gemini|claude|echo] [--scripted] [--budget N]`

Runs the memory layer in-process with a background worker and a chat loop; answers come from `playground/responder.py`
(chosen by `LLM_PROVIDER`, using `GEMINI_API_KEY` / Claude credentials from `.env`; falls back to an echo responder when no key is set).
`--scripted` uses the offline stand-in extractor instead of a real LLM for memory extraction.
Commands: `/help`, `/topics`, `/topic <name>`, `/new` (end session, wait for extraction, start next), `/end`, `/memories`, `/digest`,
`/explain <query>`, `/jobs`, `/quit`. Memory is in-memory and lost on exit.
