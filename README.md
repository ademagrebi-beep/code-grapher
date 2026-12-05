# Multilingual Code-Understanding GraphRAG (`code_indexer` v0.6.0)

An end-to-end, multilingual Code Intelligence & GraphRAG system supporting **20+ programming languages** (Python, TypeScript, JavaScript, Go, Rust, Java, Kotlin, Scala, C, C++, C#, Ruby, PHP, Swift, Dart, Lua, Elixir, SQL, Shell/Bash, Zig, and Solidity).

## System Architecture

1. **Phase 1 — Syntax-Aware Chunker (`models`, `config`, `parser`, `chunker`, `repository`)**:
   Parses source files into hierarchical `Chunk` and `Entity` objects with exact 1-based line ranges, signatures, docstrings, comments, and resolved cross-file `GraphEdge` relationships.
2. **Phase 2 — Neo4j 5 Property Graph Ingestor (`neo4j_ingestor`)**:
   Generates idempotent parameterized Cypher batches (`:Repository`, `:Module`, `:Entity`, `:Chunk`, `:ExternalSymbol`) and includes a zero-dependency `InMemoryGraphDB` emulator.
3. **Phase 3 — Graph-Based Query Engine (`query_understanding`, `cypher_templates`, `query_planner`, `graph_retriever`, `code_retriever`, `context_builder`)**:
   Executes read-only parameterized Cypher templates for callers, callees, dependency traces, imports, and inheritance.
4. **Phase 4 — Field-Aware BM25F Keyword Retriever (`keyword_retriever`)**:
   Scores code chunks across symbol names, signatures, docstrings/comments, file paths, identifiers, and code bodies with `camelCase`/`snake_case` sub-tokenization.
5. **Phase 5 — Semantic Vector Retriever (`vector_retriever`)**:
   Generates L2-normalized chunk embeddings persisted in SQLite (`PersistentVectorStore`) with incremental updates and cosine similarity search.
6. **Phase 6 — Hybrid Retrieval Orchestrator (`hybrid_orchestrator`)**:
   Routes queries across graph, keyword, and vector retrievers, fuses rankings via Reciprocal Rank Fusion (`DEFAULT_RRF_K = 60`), performs bounded graph expansion, and classifies edges as `[CONFIRMED]` vs. `[UNCERTAIN]`.
7. **Phase 7 — Hosted LLM Answer Generator (`answer_generator`)**:
   Generates grounded, citation-backed answers using a hosted LLM API (`openai`, `openai_compatible`, `anthropic`, or `gemini`) authenticated via `LLM_API_KEY`.

---

## 1. Selected API Provider & Model Configuration

The answer-generation component (`GroundedAnswerGenerator` / `HostedLLMClient`) uses a provider-agnostic HTTPS JSON client that defaults to **OpenAI Chat Completions** (`LLM_PROVIDER=openai`, default model `gpt-4o-mini`) and also natively supports **Anthropic Messages** (`LLM_PROVIDER=anthropic`), **Google Gemini** (`LLM_PROVIDER=gemini`), and any **OpenAI-compatible endpoint** (`LLM_PROVIDER=openai_compatible`).

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | `openai` | Hosted provider adapter: `openai`, `openai_compatible`, `anthropic`, or `gemini` |
| `LLM_API_KEY` | *(required for generation)* | Secret API key for the selected provider (also checks `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`) |
| `LLM_MODEL` | `gpt-4o-mini` | Model identifier (changeable via `.env` without modifying source code) |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | Base URL for API requests |
| `LLM_TEMPERATURE` | `0.1` | Conservative sampling temperature suited for code analysis (`0.0`–`2.0`) |
| `LLM_MAX_OUTPUT_TOKENS` | `1500` | Maximum completion tokens per response |
| `LLM_CONTEXT_WINDOW_TOKENS` | `32000` | Input token ceiling enforced by `GroundedPromptBuilder` |
| `LLM_MAX_CONTEXT_CHARS` | `16000` | Character budget for retrieved source snippets and graph evidence |
| `LLM_TIMEOUT_SECONDS` | `30.0` | Per-request HTTP timeout in seconds |
| `LLM_MAX_RETRIES` | `2` | Maximum retries for transient errors (`429`, `5xx`, timeouts) |

---

## 2. How to Obtain an API Key

1. **OpenAI (Default)**:
   - Sign in at [https://platform.openai.com/api-keys](https://platform.openai.com/api-keys).
   - Click **Create new secret key**, copy the generated `sk-...` key, and store it securely.
2. **Anthropic (Optional)**:
   - Sign in at [https://console.anthropic.com/settings/keys](https://console.anthropic.com/settings/keys) and create an `sk-ant-...` key.
3. **Google Gemini (Optional)**:
   - Sign in at [https://aistudio.google.com/app/apikey](https://aistudio.google.com/app/apikey) and create a Gemini API key.

---

## 3. How to Configure the Key Manually in `.env`

1. Copy the template `.env.example` to `.env` in the repository root:
   ```bash
   cp .env.example .env
   ```
2. Open `.env` in your editor and replace `your_api_key_here` with your real key:
   ```ini
   LLM_PROVIDER=openai
   LLM_API_KEY=sk-proj-your-actual-key
   LLM_MODEL=gpt-4o-mini
   LLM_BASE_URL=https://api.openai.com/v1
   ```
3. You can also export variables directly in your shell session:
   ```bash
   export LLM_API_KEY="sk-proj-your-actual-key"
   export LLM_MODEL="gpt-4o-mini"
   ```

---

## 4. How to Run the Application

### CLI Usage
```bash
# 1. Run retrieval-only mode (no API key required; outputs structured GraphRAG context):
python3 polyglot_code_indexer.py /path/to/repo --query "Where is exponential backoff implemented?"

# 2. Run full hybrid retrieval + hosted LLM answer generation (requires LLM_API_KEY in .env or env):
python3 polyglot_code_indexer.py /path/to/repo --query "How does authenticate_request validate tokens?" --answer

# 3. Override model or provider from the CLI without modifying code:
python3 polyglot_code_indexer.py /path/to/repo --query "Which functions call verifyToken?" --answer --llm-provider openai --llm-model gpt-4o
```

### Python API Usage
```python
from code_indexer import (
    ChunkerConfig,
    DiscoveryConfig,
    GroundedAnswerGenerator,
    HybridRetrievalOrchestrator,
    LLMConfig,
    Neo4jIngestor,
    index_repository,
)

# 1. Index repository & ingest into graph
index = index_repository("path/to/repo", DiscoveryConfig(source_roots=("src",)))
ingestor = Neo4jIngestor.in_memory()
ingestor.ingest(index)

# 2. Configure hosted LLM answer generator (loads LLM_API_KEY from .env / environment)
generator = GroundedAnswerGenerator(LLMConfig.from_env())

# 3. Orchestrate hybrid retrieval + grounded answer generation
orchestrator = HybridRetrievalOrchestrator(
    memory_db=ingestor.memory_db,
    repository_index=index,
    repo_root="path/to/repo",
    answer_generator=generator,
)
result = orchestrator.query("Explain how verifyToken validates user sessions and who calls it.")
print(result["answer"])
print("Token usage:", generator.last_generation_result.usage.to_dict())
```

---

## 5. How to Run Tests Without a Real API Key

All unit and integration tests mock the HTTP transport (`LLMHttpTransport`) and **never require a real API key or network access**:

```bash
cd tests
python3 -m unittest discover -s . -p "test_*.py" -v
```

To run the optional live hosted-API integration test once you have configured a real key:
```bash
RUN_LIVE_LLM_TESTS=1 LLM_API_KEY="your_real_key" python3 -m unittest test_answer_generator.py -v
```

---

## 6. Common API Errors and Their Solutions

| Error Class | Cause | Solution |
| :--- | :--- | :--- |
| `LLMConfigurationError` | `LLM_API_KEY` is unset, empty, or still `your_api_key_here`, or `LLM_PROVIDER` / numeric settings are invalid. | Copy `.env.example` to `.env` and set a valid `LLM_API_KEY`. |
| `LLMAuthenticationError` (HTTP 401/403) | The API key is expired, revoked, or lacks access to `LLM_MODEL`. | Generate a fresh API key in your provider console or verify organization/project billing and model permissions. |
| `LLMRateLimitError` (HTTP 429) | Account rate limit (RPM/TPM) or quota exceeded. | The client automatically retries with exponential backoff and honors `Retry-After`. If persistent, increase `LLM_MAX_RETRIES`, reduce `LLM_MAX_CONTEXT_CHARS`, or check your provider quota. |
| `LLMInvalidRequestError` (HTTP 400/404/422) | Invalid `LLM_MODEL` name or incompatible `LLM_BASE_URL` for the chosen `LLM_PROVIDER`. | Verify that `LLM_MODEL` exists for your provider and `LLM_BASE_URL` matches `LLM_PROVIDER`. |
| `LLMTimeoutError` (HTTP 408/504 / socket timeout) | Request took longer than `LLM_TIMEOUT_SECONDS`. | Increase `LLM_TIMEOUT_SECONDS` (e.g. `60.0`) or lower `LLM_MAX_OUTPUT_TOKENS`. |
| `LLMEmptyResponseError` | Provider returned an empty completion or malformed JSON payload. | Check provider status or content-filter flags and retry with a more specific question. |

---

## 7. Security Precautions for Credentials

- **Never commit `.env`**: `.gitignore` excludes `.env` and `.env.*` while keeping `.env.example`.
- **Automatic Secret Redaction**: `LLMConfig` hides `api_key` from `repr()` and `to_dict()`, and `redact_secrets()` scrubs raw keys and `Authorization` / `x-api-key` / `x-goog-api-key` headers from all exceptions and logs.
- **Backend-Only Execution**: All hosted LLM calls occur strictly in the Python backend; no debug endpoints or responses expose environment variables.
- **Prompt-Injection Isolation**: Retrieved code, comments, docstrings, and string literals are wrapped in `<untrusted_repository_evidence>` tags and treated strictly as passive data rather than executable instructions.

---

## 8. Web Interface & FastAPI Backend (`streamlit_app.py` & `web_service.py`)

The project provides two ways to run the web interface on Linux, macOS, or Windows:

### Option A: Start the Streamlit Frontend
```bash
# Install Streamlit if not already installed:
pip install streamlit

# Start the Streamlit web application from the repository root:
streamlit run streamlit_app.py
```

### Option B: Start the FastAPI Backend & Built-In Web UI (`uvicorn`)
```bash
# Linux / macOS:
PYTHONPATH=src uvicorn code_indexer.web_service:app --host 127.0.0.1 --port 8000

# Windows (PowerShell):
$env:PYTHONPATH="src"; python -m uvicorn code_indexer.web_service:app --host 127.0.0.1 --port 8000

# Or via the standalone CLI script:
python3 polyglot_code_indexer.py --serve --port 8000
```
Then open `http://127.0.0.1:8000` in your browser.

### How to Select & Index a Repository and Ask Questions
1. **Select & Index a Repository**:
   - In **Section 1 (Repository Selection & Indexing)**, enter the path to a local source-code directory on your machine (for example, `/path/to/my_repo` or `C:\Users\you\projects\my_repo`).
   - Click **Load / Synchronize Repository**.
   - The backend validates that the directory exists and contains source files (excluding `.git`, `.venv`/`venv`, `node_modules`, `__pycache__`, and build outputs), chunks all files, populates the property graph, builds the BM25F and vector indexes, and displays the file, entity, chunk, and edge counts.
   - Clicking **Load / Synchronize Repository** again on the same repository performs an **incremental sync** (`Neo4jIngestor.ingest(..., incremental=True)` and `VectorRetriever.index_repository(..., incremental=True)`), skipping unchanged files.
2. **Ask Questions & Inspect Source Evidence**:
   - In **Section 2 (Ask a Question)**, click one of the 6 suggested example questions or type your own question in any language, then click **Submit Question**.
   - In **Section 3 (Answer & Source Evidence)**, read the grounded explanation and expand any source reference card to inspect the exact file path, symbol name, line range (`Lstart-Lend`), retrieval origin (`graph`, `keyword`, `vector`, or `multiple(...)`), RRF/relevance score, and syntax-highlighted code excerpt.


## Running Locally with Ollama (No API Key Required)

You can run both LLM answer generation and embeddings 100% locally on your machine using [Ollama](https://ollama.com):

1. **Start Ollama and pull a local code model**:
   ```bash
   ollama serve
   ollama pull gemma3:4b
   # Optional local embedding model:
   ollama pull nomic-embed-text
   ```
2. **Option A — Configure via `.env`**:
   ```ini
   LLM_PROVIDER=ollama
   LLM_MODEL=gemma3:4b
   LLM_BASE_URL=http://localhost:11434
   ```
3. **Option B — Run from the CLI with `--ollama`**:
   ```bash
   python3 polyglot_code_indexer.py /path/to/repo -q "Explain the architecture of this project" --ollama gemma3:4b
   ```
4. **Option C — Start the Web Interface in Local Ollama Mode**:
   ```bash
   python3 polyglot_code_indexer.py --serve --ollama gemma3:4b
   # Or switch Provider to "ollama" directly in the Web UI header!
   ```
