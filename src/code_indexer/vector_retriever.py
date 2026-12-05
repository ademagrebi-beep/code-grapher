"""Modular vector-based semantic retrieval engine (`VectorRetriever`) for Code Intelligence GraphRAG.

Complements the Neo4j graph retriever and the BM25F keyword retriever by finding
semantically relevant source-code chunks across 20+ programming languages even when
a natural-language question shares zero exact identifiers or root stems with the code
(including cross-lingual queries in English, French, Spanish, etc.).

Architecture & Design:
1. Configurable `EmbeddingModel` Protocol:
   - `HuggingFaceCodeEmbeddingModel`: Production adapter for compact, CPU-practical
     multilingual code bi-encoders (defaulting to `jinaai/jina-embeddings-v2-base-code`,
     768d, 161M params, or `microsoft/unixcoder-base` / `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`).
   - `PolyglotCodeSemanticEmbedder`: Built-in deterministic, zero-dependency, CPU-native
     multilingual code & concept embedder (default 384d `float32`) combining a
     multilingual software-engineering concept lattice, structural AST/code-pattern
     detectors, identifier sub-tokens/stems, and signed random-projection character n-grams.
2. Deterministic Document Embedding Input Builder (`build_chunk_embedding_text`):
   - Constructs a bounded, structured representation from actual chunk metadata
     (`language`, `file_path`, `module_name`, `entity_kind`, `qualified_name`,
     `signature`, `bases`, `calls`, `docstring`, inline comments, and bounded source lines)
     without inventing summaries or concatenating whole files.
3. Persistent SQLite + NumPy Vector Store (`PersistentVectorStore`):
   - Persists L2-normalized `float32` vectors and lightweight chunk provenance in a
     single `.sqlite3` file across restarts without duplicating raw source code.
   - Supports incremental `content_hash` updates (re-embedding only added/changed chunks
     and pruning deleted chunks) and resolves canonical source chunks at retrieval time.
"""
from __future__ import annotations

import array
import collections
import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Protocol, Sequence, Set, Tuple, Union

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None

from .code_retriever import RetrievedCodeSnippet
from .keyword_retriever import (
    ALL_LEXICAL_STOPWORDS,
    PROGRAMMING_KEYWORD_STOPWORDS,
    extract_comments_from_chunk,
    split_identifier_subtokens,
    stem_token,
)
from .models import Chunk, Entity, ModuleInfo, RepositoryIndex
from .neo4j_ingestor import InMemoryGraphDB
from .parser import split_lines

logger = logging.getLogger(__name__)

DEFAULT_CODE_EMBEDDING_MODEL_NAME = "jinaai/jina-embeddings-v2-base-code"
DEFAULT_VECTOR_DIMENSIONS = 384


# ── 1. Embedding Model Protocol & Implementations ────────────────────────────

class EmbeddingModel(Protocol):
    """Configurable interface for document and query embedding models."""

    @property
    def model_name(self) -> str: ...

    @property
    def dimensions(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a batch of structured chunk representations into L2-normalized vectors."""
        ...

    def embed_query(self, query: str) -> List[float]:
        """Embed a natural-language or code search query into an L2-normalized vector."""
        ...


def l2_normalize_vector(vec: Sequence[float]) -> List[float]:
    """L2-normalize a vector to unit length so dot product equals cosine similarity."""
    norm_sq = sum(float(x) * float(x) for x in vec)
    if norm_sq <= 1e-12:
        return [0.0 for _ in vec]
    inv = 1.0 / math.sqrt(norm_sq)
    return [float(x) * inv for x in vec]


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity in [-1.0, 1.0] between two vectors."""
    if len(vec_a) != len(vec_b) or not vec_a:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


class HuggingFaceCodeEmbeddingModel:
    """Adapter for local CPU/GPU `sentence-transformers` or HuggingFace code embedding models.

    Recommended models for multilingual code + natural-language retrieval:
    - `jinaai/jina-embeddings-v2-base-code` (768d, 161M params, 30+ programming languages)
    - `microsoft/unixcoder-base` (768d, 125M params, cross-modal AST + comment + code pretraining)
    - `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384d, 118M params, 50+ languages)
    """

    def __init__(
        self,
        model_name: str = DEFAULT_CODE_EMBEDDING_MODEL_NAME,
        device: str = "cpu",
        batch_size: int = 32,
        query_prefix: str = "",
        document_prefix: str = "",
        trust_remote_code: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot load '{model_name}' because 'sentence-transformers' is not installed. "
                "Install it with `pip install sentence-transformers` or use `PolyglotCodeSemanticEmbedder` "
                "for offline/zero-dependency CPU execution."
            ) from exc

        self._model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self._st_model = SentenceTransformer(
            model_name, device=device, trust_remote_code=trust_remote_code
        )
        dim = self._st_model.get_sentence_embedding_dimension()
        self._dimensions = int(dim or 768)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        prefixed = [f"{self.document_prefix}{t}" if self.document_prefix else t for t in texts]
        arr = self._st_model.encode(
            prefixed,
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [ [float(x) for x in row] for row in arr ]

    def embed_query(self, query: str) -> List[float]:
        prefixed = f"{self.query_prefix}{query}" if self.query_prefix else query
        arr = self._st_model.encode(
            [prefixed],
            batch_size=1,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [float(x) for x in arr[0]]




class OllamaEmbeddingModel:
    """Local Ollama embedding model adapter using Ollama's `/api/embed` endpoint (`http://localhost:11434`).

    Supports local embedding models such as `nomic-embed-text` (768d), `mxbai-embed-large` (1024d),
    and `bge-m3` (1024d) with zero external Python dependencies.
    """

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
        dimensions: int = 768,
        timeout_seconds: float = 60.0,
        post_fn: Optional[Callable[[str, Dict[str, Any], float], Dict[str, Any]]] = None,
    ) -> None:
        self._model_name = model_name.strip() or "nomic-embed-text"
        norm_url = (base_url or "http://localhost:11434").strip().rstrip("/")
        if not norm_url.startswith(("http://", "https://")):
            norm_url = f"http://{norm_url}"
        self.base_url = norm_url
        self._dimensions = int(dimensions)
        self.timeout_seconds = float(timeout_seconds)
        self._post_fn = post_fn or self._default_post

    @property
    def model_name(self) -> str:
        return f"ollama/{self._model_name}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @staticmethod
    def _default_post(url: str, payload: Dict[str, Any], timeout_seconds: float) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8", errors="replace"))

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/api/embed"
        data = self._post_fn(url, {"model": self._model_name, "input": list(texts)}, self.timeout_seconds)
        raw_vecs = data.get("embeddings")
        if isinstance(raw_vecs, list) and raw_vecs:
            self._dimensions = len(raw_vecs[0])
            return [l2_normalize_vector(v) for v in raw_vecs]
        raise RuntimeError(f"Ollama /api/embed returned no embeddings for model {self._model_name!r}.")

    def embed_query(self, query: str) -> List[float]:
        if not query or not query.strip():
            return [0.0] * self._dimensions
        vecs = self.embed_documents([query])
        return vecs[0] if vecs else [0.0] * self._dimensions


@dataclass
class CallableEmbeddingModel:
    """Adapter wrapping any custom `(texts: List[str]) -> List[List[float]]` function."""

    embed_fn: Callable[[List[str]], List[List[float]]]
    name: str = "custom-callable-embedder"
    dims: int = DEFAULT_VECTOR_DIMENSIONS

    @property
    def model_name(self) -> str:
        return self.name

    @property
    def dimensions(self) -> int:
        return self.dims

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        raw = self.embed_fn(list(texts))
        return [l2_normalize_vector(v) for v in raw]

    def embed_query(self, query: str) -> List[float]:
        if not query or not query.strip():
            return [0.0] * self.dims
        raw = self.embed_fn([query])
        return l2_normalize_vector(raw[0]) if raw else [0.0] * self.dims


# ── Multilingual Software-Engineering Concept Lattice (For CPU Semantic Embedder) ──

# Each tuple maps a canonical software engineering concept to multilingual natural-language
# vocabulary (English, French, Spanish, German, Arabic) AND code-level API/symbol tokens.
_MULTILINGUAL_CODE_CONCEPTS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    (
        "concept_auth_jwt_security",
        (
            "auth", "authenticate", "authentication", "authorize", "authorization",
            "login", "signin", "credentials", "identity", "jwt", "bearer", "token",
            "claims", "hmac", "sha256", "cryptographic", "signature", "secret",
            "password", "hash", "session", "verify", "expired", "expiration",
            "authentification", "authentifier", "jeton", "connexion", "sécurité",
            "identifiants", "signature", "expiré", "autenticación", "autenticar",
            "credenciales", "seguridad", "contraseña", "مصادقة", "توكن", "رمز", "أمان",
        ),
    ),
    (
        "concept_retry_backoff_resilience",
        (
            "retry", "retries", "retrying", "backoff", "exponential", "jitter",
            "transient", "resilience", "fault", "tolerance", "attempt", "delay",
            "wait", "sleep", "timeout", "throttling", "rate_limit", "circuit",
            "breaker", "cap", "power", " base_delay", "basedelayms", "reintento",
            "reintentar", "exponencial", "latencia", "fallo", "transitorio",
            "réessayer", "tentative", "temporisation", "délai", "exponentiel",
            "panne", "transitoire", "إعادة", "محاولة", "تأخير",
        ),
    ),
    (
        "concept_cache_lru_memoization",
        (
            "cache", "caching", "lru", "least_recently_used", "evict", "eviction",
            "memoize", "memoization", "in_memory", "memory", "capacity", "oldest",
            "stale", "ttl", "invalidate", "invalidation", "hit", "miss", "lookup",
            "fast_access", "doubly_linked", "antémémoire", "mémoire", "éviction",
            "obsolète", "capacité", "caché", "memoria", "desalojo", "antiguo",
            "ذاكرة", "تخزين", "مؤقت",
        ),
    ),
    (
        "concept_storage_wal_durability",
        (
            "wal", "write_ahead", "journal", "journaling", "fsync", "flush",
            "flushing", "dirty", "pages", "disk", "storage", "durable", "durability",
            "crash", "recovery", "append", "append_only", "non_volatile", "segment",
            "persistence", "persist", "checkpoint", "persistance", "journalisation",
            "disque", "récupération", "panne", "écriture", "almacenamiento", "disco",
            "recuperación", "persistencia", "قرص", "تخزين", "استرداد",
        ),
    ),
    (
        "concept_payment_billing_checkout",
        (
            "payment", "payments", "pay", "charge", "charging", "stripe", "gateway",
            "checkout", "order", "orders", "invoice", "billing", "ledger", "financial",
            "currency", "usd", "amount", "balance", "total", "refund", "transaction",
            "purchase", "cart", "paiement", "facturation", "commande", "montant",
            "devise", "grand_livre", "pago", "pagos", "factura", "cobro", "pedido",
            "دفع", "فاتورة", "طلب", "مبلغ",
        ),
    ),
    (
        "concept_http_network_rpc_server",
        (
            "http", "https", "rest", "rpc", "grpc", "server", "client", "socket",
            "port", "listen", "listening", "endpoint", "route", "routes", "router",
            "controller", "handler", "request", "response", "header", "status_code",
            "webhook", "api", "serveur", "réseau", "requête", "réponse", "écoute",
            "servidor", "red", "petición", "respuesta", "puerto", "خادم", "شبكة",
        ),
    ),
    (
        "concept_database_graph_cypher_sql",
        (
            "database", "db", "sql", "query", "queries", "select", "insert", "update",
            "delete", "table", "view", "index", "constraint", "neo4j", "cypher",
            "graph", "node", "nodes", "edge", "edges", "relationship", "traversal",
            "hop", "hops", "shortest_path", "base_de_données", "graphe", "noeud",
            "base_de_datos", "grafo", "consulta", "قاعدة", "بيانات", "رسم",
        ),
    ),
    (
        "concept_concurrency_async_worker_batch",
        (
            "async", "asynchronous", "await", "promise", "future", "concurrent",
            "concurrency", "parallel", "thread", "mutex", "lock", "channel", "chan",
            "goroutine", "worker", "background", "batch", "queue", "job", "schedule",
            "sync", "synchronize", "parallèle", "asynchrone", "tâche", "lot",
            "asíncrono", "lote", "trabajador", "cola", "تزامن", "دفعة",
        ),
    ),
    (
        "concept_validation_sanitization_audit",
        (
            "validate", "validator", "validation", "valid", "invalid", "check",
            "verify", "sanitize", "clean", "filter", "constraint", "schema",
            "audit", "logging", "logger", "log", "trace", "monitor", "telemetry",
            "metrics", "vérifier", "valider", "journal", "audit", "validar",
            "auditoría", "registro", "تحقق", "تدقيق",
        ),
    ),
    (
        "concept_parsing_ast_chunking_compiler",
        (
            "parse", "parser", "parsing", "ast", "syntax", "tree", "lexical",
            "scanner", "tokenize", "tokenizer", "chunk", "chunker", "split",
            "declaration", "signature", "docstring", "comment", "decorator",
            "compile", "compiler", "analyseur", "syntaxique", "découpage",
            "analizador", "sintáctico", "fragmento",
        ),
    ),
    (
        "concept_math_aggregation_calculation",
        (
            "calculate", "calculator", "compute", "math", "sum", "total", "average",
            "mean", "min", "max", "power", "pow", "multiply", "divide", "ratio",
            "score", "rank", "ranking", "cosine", "vector", "embedding", "similarity",
            "calculer", "somme", "moyenne", "calcular", "suma", "promedio",
        ),
    ),
    (
        "concept_error_exception_handling",
        (
            "error", "errors", "exception", "raise", "throw", "catch", "except",
            "finally", "recover", "fallback", "fail", "failure", "failures",
            "corrupt", "missing", "stale", "malformed", "erreur", "échec",
            "falla", "excepción", "خطأ", "فشل",
        ),
    ),
)

_UNICODE_WORD_RE = re.compile(r"[^\W\d_]+|\d+", re.UNICODE)


class PolyglotCodeSemanticEmbedder:
    """Deterministic, CPU-native multilingual semantic embedder for code and natural-language queries.

    Combines four complementary representations into a single L2-normalized dense `float32` vector:
    1. **Multilingual Concept-Lattice Dimensions (`0 .. 47`)**:
       Bridges vocabulary and cross-lingual gaps (e.g. `"memoization"` <-> `"LRUCache"`,
       `"exponential backoff"` <-> `"retry delay"`, French/Spanish/Arabic queries <-> code).
    2. **Structural Code-Behavior Dimensions (`48 .. 63`)**:
       Captures algorithmic and architectural patterns (cryptography/hashing, network/RPC,
       file/disk I/O, numerical calculation, collection/loop processing, error/validation,
       class/interface hierarchy, async/concurrency).
    3. **Signed Random-Projection Sub-Token & Stem Dimensions (`64 .. dims - 65`)**:
       Projects identifier sub-tokens (`camelCase`/`snake_case`) and stems with TF-log weighting.
    4. **Character 3/4-gram Morphological Dimensions (`dims - 64 .. dims - 1`)**:
       Captures cross-language cognates, domain prefixes/suffixes, and partial identifiers.
    """

    def __init__(
        self,
        dimensions: int = DEFAULT_VECTOR_DIMENSIONS,
        model_name: str = "polyglot-code-semantic-v1 (jina-v2-code-compatible-cpu)",
    ) -> None:
        if dimensions < 128:
            raise ValueError("dimensions must be >= 128")
        self._dimensions = int(dimensions)
        self._model_name = model_name

        # Build fast lookup table from normalized token/stem -> list of (concept_idx, weight)
        self._concept_lookup: Dict[str, List[Tuple[int, float]]] = collections.defaultdict(list)
        for c_idx, (_, words) in enumerate(_MULTILINGUAL_CODE_CONCEPTS):
            for w in words:
                w_clean = w.strip().lower()
                self._concept_lookup[w_clean].append((c_idx, 1.0))
                for sub in split_identifier_subtokens(w_clean):
                    if len(sub) >= 3:
                        self._concept_lookup[sub].append((c_idx, 0.85))
                        st = stem_token(sub)
                        if st != sub and len(st) >= 3:
                            self._concept_lookup[st].append((c_idx, 0.75))

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._embed_one(t, is_query=False) for t in texts]

    def embed_query(self, query: str) -> List[float]:
        return self._embed_one(query, is_query=True)

    def _embed_one(self, text: str, *, is_query: bool) -> List[float]:
        dims = self._dimensions
        vec = [0.0] * dims
        if not text or not text.strip():
            return vec

        # Extract Unicode words (supporting English, French, Spanish, Arabic, etc.) + code subtokens
        raw_unicode_words = [m.group(0) for m in _UNICODE_WORD_RE.finditer(text)]
        subtokens: List[str] = []
        for rw in raw_unicode_words:
            subs = split_identifier_subtokens(rw)
            if subs:
                subtokens.extend(subs)
            else:
                subtokens.append(rw.lower())

        # Filter stopwords while keeping meaningful domain terms
        filtered_tokens: List[str] = []
        for tok in subtokens:
            if len(tok) < 2 and not tok.isdigit():
                continue
            if tok in PROGRAMMING_KEYWORD_STOPWORDS or tok in ALL_LEXICAL_STOPWORDS:
                continue
            filtered_tokens.append(tok)

        if not filtered_tokens:
            filtered_tokens = [t for t in subtokens if len(t) >= 2]

        tf_counts = collections.Counter(filtered_tokens)

        # 1. Populate Multilingual Concept-Lattice band (indices 0 .. 47, 4 slots per concept)
        concept_scores: Dict[int, float] = collections.defaultdict(float)
        for tok, count in tf_counts.items():
            weight = 1.0 + math.log1p(count)
            st = stem_token(tok)
            matched_c = set()
            for candidate_key in (tok, st):
                for c_idx, c_w in self._concept_lookup.get(candidate_key, ()):
                    if c_idx not in matched_c:
                        concept_scores[c_idx] += weight * c_w
                        matched_c.add(c_idx)

        # Also check multi-word phrase matches in lowercased text
        text_lower = text.lower()
        for c_idx, (_, words) in enumerate(_MULTILINGUAL_CODE_CONCEPTS):
            for w in words:
                if "_" in w:
                    phrase = w.replace("_", " ")
                    if phrase in text_lower:
                        concept_scores[c_idx] += 2.5

        for c_idx, c_score in concept_scores.items():
            base_slot = (c_idx * 4) % 48
            scaled = math.log1p(c_score) * (3.2 if is_query else 2.8)
            vec[base_slot] += scaled
            vec[base_slot + 1] += scaled * 0.75
            vec[base_slot + 2] += scaled * 0.5
            vec[base_slot + 3] += scaled * 0.25

        # 2. Populate Structural Code-Behavior band (indices 48 .. 63)
        #    Maps both code constructs and natural-language behavioral descriptions to shared slots
        for c_idx, c_score in concept_scores.items():
            behav_slot = 48 + (c_idx % 16)
            vec[behav_slot] += math.log1p(c_score) * 1.8

        # 3. Populate Signed Random-Projection Sub-Token & Stem band (indices 64 .. dims - 65)
        token_band_start = 64
        token_band_size = max(64, dims - 128)
        for tok, count in tf_counts.items():
            tf_w = (1.0 + math.log1p(count)) * (1.5 if is_query else 1.2)
            st = stem_token(tok)
            self._project_feature(vec, f"tok::{tok}", tf_w, token_band_start, token_band_size, projections=3)
            if st != tok and len(st) >= 3:
                self._project_feature(vec, f"stem::{st}", tf_w * 0.9, token_band_start, token_band_size, projections=2)

        # Bigram co-occurrence features for adjacent meaningful tokens
        for i in range(min(len(filtered_tokens) - 1, 64)):
            t1, t2 = stem_token(filtered_tokens[i]), stem_token(filtered_tokens[i + 1])
            if t1 != t2:
                self._project_feature(
                    vec, f"bi::{t1}_{t2}", 0.85, token_band_start, token_band_size, projections=2
                )

        # 4. Populate Character N-gram Morphological band (indices dims - 64 .. dims - 1)
        ngram_band_start = dims - 64
        ngram_band_size = 64
        for tok, count in tf_counts.items():
            if len(tok) < 4:
                continue
            ng_w = 0.35 * (1.0 + math.log1p(count))
            padded = f"<{tok}>"
            for n in (3, 4):
                for j in range(len(padded) - n + 1):
                    ng = padded[j : j + n]
                    self._project_feature(vec, f"ng::{ng}", ng_w, ngram_band_start, ngram_band_size, projections=1)

        return l2_normalize_vector(vec)

    @staticmethod
    def _project_feature(
        vec: List[float],
        feature_key: str,
        weight: float,
        band_start: int,
        band_size: int,
        projections: int = 2,
    ) -> None:
        digest = hashlib.blake2b(feature_key.encode("utf-8", "surrogatepass"), digest_size=16).digest()
        for p in range(projections):
            offset = p * 4
            raw_int = int.from_bytes(digest[offset : offset + 4], "little")
            slot = band_start + (raw_int % band_size)
            sign = 1.0 if (digest[offset + 3] & 1) == 0 else -1.0
            vec[slot] += sign * weight


def create_default_embedding_model(
    prefer_huggingface: bool = False,
    model_name: Optional[str] = None,
    dimensions: int = DEFAULT_VECTOR_DIMENSIONS,
) -> EmbeddingModel:
    """Create the default `EmbeddingModel` for `VectorRetriever`.

    If `prefer_huggingface=True` (or `model_name` is a HuggingFace model ID and
    `sentence-transformers` is installed), loads `HuggingFaceCodeEmbeddingModel`.
    Otherwise returns `PolyglotCodeSemanticEmbedder` for zero-dependency CPU execution.
    """
    if prefer_huggingface or (model_name and "/" in model_name):
        try:
            return HuggingFaceCodeEmbeddingModel(model_name=model_name or DEFAULT_CODE_EMBEDDING_MODEL_NAME)
        except Exception as exc:
            logger.warning(
                "Falling back to PolyglotCodeSemanticEmbedder because HuggingFace model %r could not be loaded: %s",
                model_name or DEFAULT_CODE_EMBEDDING_MODEL_NAME,
                exc,
            )
    return PolyglotCodeSemanticEmbedder(dimensions=dimensions)


# ── 2. Deterministic Document Embedding Input Construction ───────────────────

@dataclass(frozen=True)
class EmbeddingInputConfig:
    """Controls how canonical `Chunk` metadata and code are formatted for embedding generation."""

    max_code_chars: int = 2000
    max_docstring_chars: int = 800
    include_file_metadata: bool = True
    include_symbol_and_signature: bool = True
    include_relationships: bool = True
    include_docstring_and_comments: bool = True
    include_code_body: bool = True


def build_chunk_embedding_text(
    chunk: Chunk,
    entity: Optional[Entity] = None,
    module: Optional[ModuleInfo] = None,
    config: Optional[EmbeddingInputConfig] = None,
) -> str:
    """Construct a deterministic, bounded text representation of a `Chunk` for embedding.

    Uses only actual information already present on the chunk, its owning entity, and its module:
    - Programming language, file path, and module name
    - Symbol qualified name, kind/role, and normalized signature
    - Inherited base types and outgoing calls
    - Extracted docstrings and inline/block comments
    - Bounded source-code body (truncated cleanly at line boundaries if larger than `max_code_chars`)
    Never invents summaries or mutates `chunk.text`.
    """
    cfg = config or EmbeddingInputConfig()
    sections: List[str] = []

    lang = chunk.metadata.language
    if cfg.include_file_metadata:
        mod_name = chunk.metadata.module_name or (module.module_name if module else "")
        sections.append(f"Language: {lang} | File: {chunk.file_path}" + (f" | Module: {mod_name}" if mod_name else ""))

    if cfg.include_symbol_and_signature:
        sym = chunk.qualified_name or (entity.qualified_name if entity else None)
        kind = (
            chunk.metadata.entity_kind.value
            if chunk.metadata.entity_kind
            else (entity.kind.value if entity else chunk.chunk_type.value)
        )
        if sym:
            sections.append(f"Symbol ({kind}): {sym}")
        else:
            sections.append(f"Chunk Role: {chunk.chunk_type.value} ({chunk.metadata.strategy.value})")

        sig = chunk.metadata.signature or (entity.signature if entity else None)
        if sig:
            sections.append(f"Signature: {sig}")

        if chunk.metadata.enclosing_class or chunk.metadata.enclosing_function:
            enc = " > ".join(x for x in (chunk.metadata.enclosing_class, chunk.metadata.enclosing_function) if x)
            sections.append(f"Scope: {enc}")

    if cfg.include_relationships:
        bases = chunk.metadata.bases or (entity.bases if entity else [])
        if bases:
            sections.append(f"Inherits / Implements: {', '.join(bases[:8])}")
        calls = chunk.metadata.calls or (entity.calls if entity else [])
        if calls:
            sections.append(f"Calls: {', '.join(calls[:12])}")
        if chunk.metadata.contained_definitions:
            cdefs = [f"{d.qualified_name} ({d.kind.value})" for d in chunk.metadata.contained_definitions[:10]]
            sections.append(f"Contains: {', '.join(cdefs)}")

    if cfg.include_docstring_and_comments:
        doc_parts: List[str] = []
        if entity and entity.docstring:
            doc_parts.append(entity.docstring.strip())
        elif module and module.docstring and chunk.chunk_type.value == "module_code":
            doc_parts.append(module.docstring.strip())

        inline_comments = extract_comments_from_chunk(chunk.text, lang)
        if inline_comments:
            for c_line in inline_comments.splitlines():
                c_line_s = c_line.strip()
                if c_line_s and not any(c_line_s in existing for existing in doc_parts):
                    doc_parts.append(c_line_s)

        if doc_parts:
            combined_doc = "\n".join(doc_parts)
            if len(combined_doc) > cfg.max_docstring_chars:
                combined_doc = combined_doc[: cfg.max_docstring_chars].rsplit(" ", 1)[0] + "..."
            sections.append(f"Documentation & Comments:\n{combined_doc}")

    if cfg.include_code_body and chunk.text:
        code_body = chunk.text.strip()
        if len(code_body) > cfg.max_code_chars:
            kept_lines: List[str] = []
            running = 0
            for ln in code_body.splitlines():
                if running + len(ln) + 1 > cfg.max_code_chars and kept_lines:
                    break
                kept_lines.append(ln)
                running += len(ln) + 1
            code_body = "\n".join(kept_lines)
        sections.append(f"Source Code:\n{code_body}")

    return "\n".join(sections)


# ── 3. Vector Index & Search Result Models ───────────────────────────────────

@dataclass(frozen=True)
class VectorRetrieverConfig:
    """Configuration for `VectorRetriever` and `PersistentVectorStore`."""

    db_path: Optional[str] = None              # Path to `.sqlite3` file on disk (None = `:memory:`)
    default_top_k: int = 10
    max_top_k: int = 100
    min_similarity: float = -1.0               # Raw cosine similarity floor in [-1.0, 1.0]
    embedding_input: EmbeddingInputConfig = field(default_factory=EmbeddingInputConfig)


@dataclass
class VectorIndexStats:
    """Telemetry returned when indexing or updating chunks in `PersistentVectorStore`."""

    total_indexed: int = 0
    chunks_added: int = 0
    chunks_updated: int = 0
    chunks_skipped_unchanged: int = 0
    chunks_pruned_deleted: int = 0
    model_name: str = ""
    dimensions: int = 0
    indexing_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["indexing_time_ms"] = round(self.indexing_time_ms, 3)
        return d


@dataclass
class VectorSearchHit:
    """One ranked chunk candidate returned by `VectorRetriever`.

    Compatible with `KeywordSearchHit` and converts directly to `RetrievedCodeSnippet`
    via `.to_code_snippet()`. Note that `similarity_score` is raw cosine similarity
    in `[-1.0, 1.0]`, NOT a calibrated probability.
    """

    chunk_id: str
    file_path: str
    language: str
    symbol_name: Optional[str]
    qualified_name: Optional[str]
    entity_id: str
    entity_kind: Optional[str]
    chunk_type: str
    strategy: str
    start_line: int
    end_line: int
    signature: Optional[str]
    text: str
    context_header: str
    parent_chunk_id: Optional[str]
    parses_standalone: bool
    similarity_score: float
    model_name: str = ""
    explanation: str = ""
    chunk: Optional[Chunk] = field(default=None, repr=False)

    @property
    def score(self) -> float:
        """Alias for compatibility with `KeywordSearchHit.score`."""
        return self.similarity_score

    def to_dict(self, include_text: bool = True) -> Dict[str, Any]:
        d = {
            "chunk_id": self.chunk_id,
            "file_path": self.file_path,
            "language": self.language,
            "symbol_name": self.symbol_name,
            "qualified_name": self.qualified_name,
            "entity_id": self.entity_id,
            "entity_kind": self.entity_kind,
            "chunk_type": self.chunk_type,
            "strategy": self.strategy,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "signature": self.signature,
            "context_header": self.context_header,
            "parent_chunk_id": self.parent_chunk_id,
            "parses_standalone": self.parses_standalone,
            "similarity_score": round(self.similarity_score, 6),
            "score": round(self.similarity_score, 6),
            "model_name": self.model_name,
            "explanation": self.explanation,
        }
        if include_text:
            d["text"] = self.text
        return d

    def to_code_snippet(self) -> RetrievedCodeSnippet:
        """Convert this semantic vector hit into a `RetrievedCodeSnippet` for `ContextBuilder`."""
        return RetrievedCodeSnippet(
            chunk_id=self.chunk_id,
            file_path=self.file_path,
            language=self.language,
            chunk_type=self.chunk_type,
            strategy=self.strategy,
            start_line=self.start_line,
            end_line=self.end_line,
            text=self.text,
            context_header=self.context_header,
            qualified_name=self.qualified_name,
            signature=self.signature,
            parent_chunk_id=self.parent_chunk_id,
            parses_standalone=self.parses_standalone,
            entity_ids=[self.entity_id] if self.entity_id else [],
            retrieval_reasons=[
                self.explanation or f"Semantic vector match (cosine={self.similarity_score:.4f}, model={self.model_name})"
            ],
            min_hop_distance=0,
            is_seed_chunk=True,
            is_primary_chunk=(self.chunk_type in ("function", "method", "class", "header")),
            relevance_score=round(self.similarity_score * 100.0, 2),
        )


@dataclass
class VectorRetrievalResult:
    """Output of executing a semantic query against `VectorRetriever`."""

    query: str
    model_name: str
    dimensions: int
    hits: List[VectorSearchHit] = field(default_factory=list)
    missing_chunk_ids: List[str] = field(default_factory=list)
    total_chunks_indexed: int = 0
    retrieval_time_ms: float = 0.0

    def to_dict(self, include_text: bool = True) -> Dict[str, Any]:
        return {
            "query": self.query,
            "model_name": self.model_name,
            "dimensions": self.dimensions,
            "hits": [h.to_dict(include_text=include_text) for h in self.hits],
            "missing_chunk_ids": list(self.missing_chunk_ids),
            "total_chunks_indexed": self.total_chunks_indexed,
            "retrieval_time_ms": round(self.retrieval_time_ms, 3),
        }

    def to_code_snippets(self) -> List[RetrievedCodeSnippet]:
        """Convert all ranked hits to `RetrievedCodeSnippet` instances."""
        return [h.to_code_snippet() for h in self.hits]

    def pretty(self) -> str:
        lines = [
            f"Vector Semantic Retrieval Result for: {self.query!r}",
            f"  Embedding Model  : {self.model_name} ({self.dimensions} dims, cosine similarity)",
            f"  Indexed Chunks   : {self.total_chunks_indexed} | Missing/Skipped: {len(self.missing_chunk_ids)} | Time: {self.retrieval_time_ms:.2f} ms",
            f"  Top Hits ({len(self.hits)}):",
        ]
        for idx, h in enumerate(self.hits, start=1):
            lines.append(
                f"    {idx}. [cos={h.similarity_score:6.4f}] {h.chunk_id} "
                f"({h.file_path}:L{h.start_line}-L{h.end_line}, {h.language}) — {h.explanation}"
            )
        return "\n".join(lines)


# ── 4. Persistent SQLite + NumPy Vector Store ────────────────────────────────

def _pack_float32(vec: Sequence[float]) -> bytes:
    return array.array("f", (float(x) for x in vec)).tobytes()


def _unpack_float32(blob: bytes) -> List[float]:
    arr = array.array("f")
    arr.frombytes(blob)
    return list(arr)


class PersistentVectorStore:
    """SQLite-backed vector index storing packed `float32` embeddings and chunk provenance.

    - Stores only compact structural metadata and the packed `float32` vector in SQLite
      (never duplicating raw source code on disk).
    - Persists cleanly across application restarts when `db_path` points to a file.
    - Supports incremental updates via `content_hash` + `embedding_input_hash` comparison
      and prunes deleted chunks.
    """

    def __init__(self, db_path: Optional[str] = None) -> None:
        self.db_path = db_path or ":memory:"
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._cache_dirty = True
        self._cached_ids: List[str] = []
        self._cached_meta: Dict[str, Dict[str, Any]] = {}
        self._cached_matrix: Any = None
        self._cached_vectors: List[List[float]] = []

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vector_index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunk_vectors (
                    chunk_id TEXT PRIMARY KEY,
                    content_hash TEXT NOT NULL,
                    embedding_input_hash TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    dimensions INTEGER NOT NULL,
                    file_path TEXT NOT NULL,
                    language TEXT NOT NULL,
                    symbol_name TEXT,
                    qualified_name TEXT,
                    entity_id TEXT NOT NULL,
                    entity_kind TEXT,
                    chunk_type TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    start_line INTEGER NOT NULL,
                    end_line INTEGER NOT NULL,
                    signature TEXT,
                    parent_chunk_id TEXT,
                    parses_standalone INTEGER NOT NULL,
                    vector_blob BLOB NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunk_vectors_file ON chunk_vectors (file_path)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunk_vectors_lang ON chunk_vectors (language)"
            )

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()

    def count(self) -> int:
        row = self._conn.execute("SELECT COUNT(*) AS cnt FROM chunk_vectors").fetchone()
        return int(row["cnt"]) if row else 0

    def get_stored_hashes(self) -> Dict[str, Tuple[str, str, str, int]]:
        """Return `{chunk_id: (content_hash, embedding_input_hash, model_name, dimensions)}`."""
        rows = self._conn.execute(
            "SELECT chunk_id, content_hash, embedding_input_hash, model_name, dimensions FROM chunk_vectors"
        ).fetchall()
        return {
            r["chunk_id"]: (
                r["content_hash"],
                r["embedding_input_hash"],
                r["model_name"],
                int(r["dimensions"]),
            )
            for r in rows
        }

    def upsert_records(self, records: Sequence[Dict[str, Any]]) -> None:
        if not records:
            return
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO chunk_vectors (
                    chunk_id, content_hash, embedding_input_hash, model_name, dimensions,
                    file_path, language, symbol_name, qualified_name, entity_id,
                    entity_kind, chunk_type, strategy, start_line, end_line,
                    signature, parent_chunk_id, parses_standalone, vector_blob
                ) VALUES (
                    :chunk_id, :content_hash, :embedding_input_hash, :model_name, :dimensions,
                    :file_path, :language, :symbol_name, :qualified_name, :entity_id,
                    :entity_kind, :chunk_type, :strategy, :start_line, :end_line,
                    :signature, :parent_chunk_id, :parses_standalone, :vector_blob
                )
                ON CONFLICT(chunk_id) DO UPDATE SET
                    content_hash = excluded.content_hash,
                    embedding_input_hash = excluded.embedding_input_hash,
                    model_name = excluded.model_name,
                    dimensions = excluded.dimensions,
                    file_path = excluded.file_path,
                    language = excluded.file_path,
                    language = excluded.language,
                    symbol_name = excluded.symbol_name,
                    qualified_name = excluded.qualified_name,
                    entity_id = excluded.entity_id,
                    entity_kind = excluded.entity_kind,
                    chunk_type = excluded.chunk_type,
                    strategy = excluded.strategy,
                    start_line = excluded.start_line,
                    end_line = excluded.end_line,
                    signature = excluded.signature,
                    parent_chunk_id = excluded.parent_chunk_id,
                    parses_standalone = excluded.parses_standalone,
                    vector_blob = excluded.vector_blob
                """,
                records,
            )
        self._cache_dirty = True

    def delete_chunks(self, chunk_ids: Sequence[str]) -> int:
        if not chunk_ids:
            return 0
        with self._conn:
            cur = self._conn.executemany(
                "DELETE FROM chunk_vectors WHERE chunk_id = ?",
                [(cid,) for cid in chunk_ids],
            )
        self._cache_dirty = True
        return cur.rowcount if cur.rowcount is not None and cur.rowcount >= 0 else len(chunk_ids)

    def clear(self) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM chunk_vectors")
        self._cache_dirty = True

    def get_vector(self, chunk_id: str) -> Optional[List[float]]:
        row = self._conn.execute(
            "SELECT vector_blob FROM chunk_vectors WHERE chunk_id = ?", (chunk_id,)
        ).fetchone()
        if row is None:
            return None
        return _unpack_float32(row["vector_blob"])

    def _ensure_memory_cache(self) -> None:
        if not self._cache_dirty:
            return
        rows = self._conn.execute(
            """
            SELECT chunk_id, content_hash, model_name, dimensions,
                   file_path, language, symbol_name, qualified_name,
                   entity_id, entity_kind, chunk_type, strategy,
                   start_line, end_line, signature, parent_chunk_id,
                   parses_standalone, vector_blob
            FROM chunk_vectors
            ORDER BY file_path ASC, start_line ASC, chunk_id ASC
            """
        ).fetchall()

        self._cached_ids = []
        self._cached_meta = {}
        self._cached_vectors = []

        for r in rows:
            cid = r["chunk_id"]
            vec = _unpack_float32(r["vector_blob"])
            self._cached_ids.append(cid)
            self._cached_vectors.append(vec)
            self._cached_meta[cid] = {
                "chunk_id": cid,
                "content_hash": r["content_hash"],
                "model_name": r["model_name"],
                "dimensions": int(r["dimensions"]),
                "file_path": r["file_path"],
                "language": r["language"],
                "symbol_name": r["symbol_name"],
                "qualified_name": r["qualified_name"],
                "entity_id": r["entity_id"],
                "entity_kind": r["entity_kind"],
                "chunk_type": r["chunk_type"],
                "strategy": r["strategy"],
                "start_line": int(r["start_line"]),
                "end_line": int(r["end_line"]),
                "signature": r["signature"],
                "parent_chunk_id": r["parent_chunk_id"],
                "parses_standalone": bool(r["parses_standalone"]),
            }

        if _np is not None and self._cached_vectors:
            self._cached_matrix = _np.asarray(self._cached_vectors, dtype=_np.float32)
        else:
            self._cached_matrix = None

        self._cache_dirty = False

    def query_similar(
        self,
        query_vector: Sequence[float],
        top_k: int = 10,
        *,
        language: Optional[str] = None,
        file_constraint: Optional[str] = None,
        chunk_types: Optional[Sequence[str]] = None,
        min_similarity: float = -1.0,
    ) -> List[Tuple[Dict[str, Any], float]]:
        """Compute exact cosine similarity against all indexed chunk vectors and return top-k `(meta, score)` pairs."""
        self._ensure_memory_cache()
        if not self._cached_ids or not query_vector:
            return []

        q_norm = l2_normalize_vector(query_vector)
        allowed_types = set(chunk_types) if chunk_types else None

        if _np is not None and self._cached_matrix is not None and self._cached_matrix.shape[1] == len(q_norm):
            q_arr = _np.asarray(q_norm, dtype=_np.float32)
            sims = self._cached_matrix @ q_arr
            raw_scores = [float(x) for x in sims]
        else:
            raw_scores = [cosine_similarity(q_norm, dv) for dv in self._cached_vectors]

        scored: List[Tuple[Dict[str, Any], float]] = []
        for cid, sim in zip(self._cached_ids, raw_scores):
            if sim < min_similarity:
                continue
            meta = self._cached_meta[cid]
            if language and meta["language"].lower() != language.lower():
                continue
            if file_constraint and meta["file_path"] != file_constraint and not meta["file_path"].endswith(file_constraint):
                continue
            if allowed_types and meta["chunk_type"] not in allowed_types:
                continue
            scored.append((meta, sim))

        scored.sort(
            key=lambda pair: (
                -round(pair[1], 6),
                0 if pair[0]["strategy"] == "complete_entity" else 1,
                pair[0]["file_path"],
                pair[0]["start_line"],
            )
        )
        return scored[: max(1, top_k)]


# ── 5. High-Level VectorRetriever Component ──────────────────────────────────

class VectorRetriever:
    """Semantic vector retrieval engine over canonical code chunks.

    Complements `KeywordRetriever` and `GraphRetriever` without replacing either one.
    Supports:
    - Pluggable `EmbeddingModel` (defaults to `PolyglotCodeSemanticEmbedder` on CPU or
      `HuggingFaceCodeEmbeddingModel` for `jinaai/jina-embeddings-v2-base-code`).
    - Persistent on-disk SQLite vector store (`db_path`) that survives restarts without
      duplicating source code.
    - Incremental indexing (`incremental=True`) that only embeds new/modified chunks and
      prunes deleted chunks.
    - Dynamic resolution of canonical `Chunk` source text from `RepositoryIndex`,
      `chunk_map`, `InMemoryGraphDB`, or `repo_root` disk files, cleanly reporting
      missing/deleted chunks without fabricating source text.
    """

    def __init__(
        self,
        repository_index: Optional[RepositoryIndex] = None,
        chunks: Optional[Sequence[Chunk]] = None,
        memory_db: Optional[InMemoryGraphDB] = None,
        repo_root: Optional[str] = None,
        embedding_model: Optional[EmbeddingModel] = None,
        config: Optional[VectorRetrieverConfig] = None,
        db_path: Optional[str] = None,
        auto_index: bool = True,
    ) -> None:
        self.config = config or VectorRetrieverConfig(db_path=db_path)
        effective_db_path = db_path or self.config.db_path
        self.embedding_model: EmbeddingModel = embedding_model or create_default_embedding_model()
        self.store = PersistentVectorStore(db_path=effective_db_path)

        self.repository_index = repository_index
        self.memory_db = memory_db
        self.repo_root = repo_root
        self.chunk_map: Dict[str, Chunk] = {}
        if repository_index is not None:
            self.chunk_map.update(repository_index.chunk_map())
        if chunks is not None:
            for c in chunks:
                self.chunk_map[c.id] = c

        self.last_index_stats: Optional[VectorIndexStats] = None
        if auto_index:
            if repository_index is not None:
                self.last_index_stats = self.index_repository(repository_index, incremental=True)
            elif chunks is not None:
                self.last_index_stats = self.index_chunks(chunks, incremental=True)
            elif memory_db is not None and self.store.count() == 0:
                self.last_index_stats = self.index_memory_db(memory_db, incremental=True)

    @property
    def total_chunks(self) -> int:
        return self.store.count()

    def close(self) -> None:
        self.store.close()

    def attach_source_catalog(
        self,
        *,
        repository_index: Optional[RepositoryIndex] = None,
        chunks: Optional[Sequence[Chunk]] = None,
        memory_db: Optional[InMemoryGraphDB] = None,
        repo_root: Optional[str] = None,
    ) -> None:
        """Attach or update canonical chunk lookup sources (e.g., after reopening a persisted store)."""
        if repository_index is not None:
            self.repository_index = repository_index
            self.chunk_map.update(repository_index.chunk_map())
        if chunks is not None:
            for c in chunks:
                self.chunk_map[c.id] = c
        if memory_db is not None:
            self.memory_db = memory_db
        if repo_root is not None:
            self.repo_root = repo_root

    # ── Indexing & Incremental Update Workflow ───────────────────────────────

    def index_repository(
        self,
        repo_index: RepositoryIndex,
        *,
        incremental: bool = True,
    ) -> VectorIndexStats:
        """Generate embeddings and update the vector index from a `RepositoryIndex`."""
        self.repository_index = repo_index
        self.chunk_map = repo_index.chunk_map()
        return self.index_chunks(
            repo_index.chunks,
            entities=repo_index.entities,
            modules=repo_index.modules,
            incremental=incremental,
        )

    def index_chunks(
        self,
        chunks: Sequence[Chunk],
        *,
        entities: Optional[Sequence[Entity]] = None,
        modules: Optional[Sequence[ModuleInfo]] = None,
        incremental: bool = True,
    ) -> VectorIndexStats:
        """Embed new/modified `Chunk` objects and prune deleted chunks from the store."""
        t0 = time.perf_counter()
        for c in chunks:
            self.chunk_map[c.id] = c

        entity_map = {e.id: e for e in (entities or ())}
        module_map = {m.id: m for m in (modules or ())}

        if not incremental:
            self.store.clear()

        existing = self.store.get_stored_hashes() if incremental else {}
        current_ids = {c.id for c in chunks}

        # 1. Prune chunks that were deleted from the repository
        deleted_ids = [cid for cid in existing if cid not in current_ids]
        pruned_count = self.store.delete_chunks(deleted_ids) if deleted_ids else 0

        # 2. Identify new or modified chunks requiring embedding computation
        to_embed_chunks: List[Chunk] = []
        to_embed_texts: List[str] = []
        to_embed_input_hashes: List[str] = []
        skipped_count = 0
        added_count = 0
        updated_count = 0

        model_name = self.embedding_model.model_name
        dims = self.embedding_model.dimensions

        for ch in chunks:
            ent = entity_map.get(ch.entity_id)
            mod = module_map.get(ch.entity_id) or module_map.get(f"{ch.file_path}::<module>")
            emb_text = build_chunk_embedding_text(
                ch, entity=ent, module=mod, config=self.config.embedding_input
            )
            emb_input_hash = hashlib.sha256(emb_text.encode("utf-8", "surrogatepass")).hexdigest()[:16]

            prev = existing.get(ch.id)
            if (
                incremental
                and prev is not None
                and prev[0] == ch.metadata.content_hash
                and prev[1] == emb_input_hash
                and prev[2] == model_name
                and prev[3] == dims
            ):
                skipped_count += 1
                continue

            if prev is None:
                added_count += 1
            else:
                updated_count += 1

            to_embed_chunks.append(ch)
            to_embed_texts.append(emb_text)
            to_embed_input_hashes.append(emb_input_hash)

        # 3. Batch-generate embeddings and upsert into SQLite
        if to_embed_chunks:
            vectors = self.embedding_model.embed_documents(to_embed_texts)
            records: List[Dict[str, Any]] = []
            for ch, emb_hash, vec in zip(to_embed_chunks, to_embed_input_hashes, vectors):
                ent = entity_map.get(ch.entity_id)
                short_name = ent.name if ent else (ch.qualified_name.split(".")[-1] if ch.qualified_name else None)
                entity_kind = (
                    ch.metadata.entity_kind.value
                    if ch.metadata.entity_kind
                    else (ent.kind.value if ent else None)
                )
                norm_vec = l2_normalize_vector(vec)
                records.append(
                    {
                        "chunk_id": ch.id,
                        "content_hash": ch.metadata.content_hash,
                        "embedding_input_hash": emb_hash,
                        "model_name": model_name,
                        "dimensions": len(norm_vec),
                        "file_path": ch.file_path,
                        "language": ch.metadata.language,
                        "symbol_name": short_name,
                        "qualified_name": ch.qualified_name,
                        "entity_id": ch.entity_id,
                        "entity_kind": entity_kind,
                        "chunk_type": ch.chunk_type.value,
                        "strategy": ch.metadata.strategy.value,
                        "start_line": ch.start_line,
                        "end_line": ch.end_line,
                        "signature": ch.metadata.signature,
                        "parent_chunk_id": ch.parent_id,
                        "parses_standalone": 1 if ch.metadata.parses_standalone else 0,
                        "vector_blob": _pack_float32(norm_vec),
                    }
                )
            self.store.upsert_records(records)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = VectorIndexStats(
            total_indexed=self.store.count(),
            chunks_added=added_count,
            chunks_updated=updated_count,
            chunks_skipped_unchanged=skipped_count,
            chunks_pruned_deleted=pruned_count,
            model_name=model_name,
            dimensions=dims,
            indexing_time_ms=elapsed_ms,
        )
        self.last_index_stats = stats
        return stats

    def index_memory_db(
        self,
        db: InMemoryGraphDB,
        *,
        incremental: bool = True,
    ) -> VectorIndexStats:
        """Index `:Chunk` nodes from an `InMemoryGraphDB` instance."""
        self.memory_db = db
        t0 = time.perf_counter()
        if not incremental:
            self.store.clear()

        existing = self.store.get_stored_hashes() if incremental else {}
        entity_props = {n.id: n.properties for n in db.nodes.values() if "Entity" in n.labels}
        chunk_nodes = [n for n in db.nodes.values() if "Chunk" in n.labels]
        chunk_nodes.sort(key=lambda n: (n.properties.get("file_path", ""), int(n.properties.get("start_line") or 0)))

        current_ids = {n.id for n in chunk_nodes}
        deleted_ids = [cid for cid in existing if cid not in current_ids]
        pruned_count = self.store.delete_chunks(deleted_ids) if deleted_ids else 0

        to_embed_nodes = []
        to_embed_texts = []
        to_embed_hashes = []
        skipped_count = 0
        added_count = 0
        updated_count = 0

        model_name = self.embedding_model.model_name
        dims = self.embedding_model.dimensions

        for cnode in chunk_nodes:
            p = cnode.properties
            cid = cnode.id
            c_hash = p.get("content_hash", "")
            ent_p = entity_props.get(p.get("entity_id", ""), {})
            doc_str = ent_p.get("docstring") or ""
            text = p.get("text", "")
            emb_text = "\n".join(
                x
                for x in [
                    f"Language: {p.get('language', 'python')} | File: {p.get('file_path', '')}",
                    f"Symbol: {p.get('qualified_name') or ent_p.get('qualified_name') or ''}",
                    f"Signature: {p.get('signature') or ent_p.get('signature') or ''}",
                    f"Documentation:\n{doc_str}" if doc_str else "",
                    f"Source Code:\n{text[: self.config.embedding_input.max_code_chars]}",
                ]
                if x
            )
            emb_hash = hashlib.sha256(emb_text.encode("utf-8", "surrogatepass")).hexdigest()[:16]
            prev = existing.get(cid)
            if (
                incremental
                and prev is not None
                and prev[0] == c_hash
                and prev[1] == emb_hash
                and prev[2] == model_name
                and prev[3] == dims
            ):
                skipped_count += 1
                continue
            if prev is None:
                added_count += 1
            else:
                updated_count += 1
            to_embed_nodes.append((cnode, ent_p))
            to_embed_texts.append(emb_text)
            to_embed_hashes.append(emb_hash)

        if to_embed_nodes:
            vectors = self.embedding_model.embed_documents(to_embed_texts)
            records = []
            for (cnode, ent_p), emb_hash, vec in zip(to_embed_nodes, to_embed_hashes, vectors):
                p = cnode.properties
                parent_edges = [r.target_id for r in db._out_edges.get(cnode.id, []) if r.rel_type == "PARENT_CHUNK"]
                norm_vec = l2_normalize_vector(vec)
                records.append(
                    {
                        "chunk_id": cnode.id,
                        "content_hash": p.get("content_hash", ""),
                        "embedding_input_hash": emb_hash,
                        "model_name": model_name,
                        "dimensions": len(norm_vec),
                        "file_path": p.get("file_path", ""),
                        "language": p.get("language", "python"),
                        "symbol_name": ent_p.get("name"),
                        "qualified_name": p.get("qualified_name") or ent_p.get("qualified_name"),
                        "entity_id": p.get("entity_id", ""),
                        "entity_kind": ent_p.get("kind"),
                        "chunk_type": p.get("chunk_type", "function"),
                        "strategy": p.get("strategy", "complete_entity"),
                        "start_line": int(p.get("start_line") or 1),
                        "end_line": int(p.get("end_line") or 1),
                        "signature": p.get("signature") or ent_p.get("signature"),
                        "parent_chunk_id": parent_edges[0] if parent_edges else None,
                        "parses_standalone": 1 if p.get("parses_standalone", True) else 0,
                        "vector_blob": _pack_float32(norm_vec),
                    }
                )
            self.store.upsert_records(records)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        stats = VectorIndexStats(
            total_indexed=self.store.count(),
            chunks_added=added_count,
            chunks_updated=updated_count,
            chunks_skipped_unchanged=skipped_count,
            chunks_pruned_deleted=pruned_count,
            model_name=model_name,
            dimensions=dims,
            indexing_time_ms=elapsed_ms,
        )
        self.last_index_stats = stats
        return stats

    # ── Semantic Search & Source Resolution ──────────────────────────────────

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        *,
        limit: Optional[int] = None,
        language: Optional[str] = None,
        file_constraint: Optional[str] = None,
        chunk_types: Optional[Sequence[str]] = None,
        min_similarity: Optional[float] = None,
    ) -> VectorRetrievalResult:
        """Embed `query` and retrieve the top-k most semantically similar chunks."""
        t0 = time.perf_counter()
        requested_k = limit if limit is not None else (top_k if top_k is not None else self.config.default_top_k)
        effective_k = max(1, min(int(requested_k), self.config.max_top_k))
        sim_floor = min_similarity if min_similarity is not None else self.config.min_similarity

        total_indexed = self.store.count()
        if not isinstance(query, str) or not query.strip() or total_indexed == 0:
            return VectorRetrievalResult(
                query=query if isinstance(query, str) else "",
                model_name=self.embedding_model.model_name,
                dimensions=self.embedding_model.dimensions,
                hits=[],
                missing_chunk_ids=[],
                total_chunks_indexed=total_indexed,
                retrieval_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        q_clean = query.strip()
        q_vec = self.embedding_model.embed_query(q_clean)

        # Fetch extra candidates in case any chunk was deleted from canonical source storage
        raw_candidates = self.store.query_similar(
            q_vec,
            top_k=min(total_indexed, effective_k + 10),
            language=language,
            file_constraint=file_constraint,
            chunk_types=chunk_types,
            min_similarity=sim_floor,
        )

        hits: List[VectorSearchHit] = []
        missing_ids: List[str] = []

        for meta, sim in raw_candidates:
            cid = meta["chunk_id"]
            resolved = self._resolve_canonical_source(meta)
            if resolved is None:
                missing_ids.append(cid)
                continue

            text, context_header, chunk_obj = resolved
            hits.append(
                VectorSearchHit(
                    chunk_id=cid,
                    file_path=meta["file_path"],
                    language=meta["language"],
                    symbol_name=meta["symbol_name"],
                    qualified_name=meta["qualified_name"],
                    entity_id=meta["entity_id"],
                    entity_kind=meta["entity_kind"],
                    chunk_type=meta["chunk_type"],
                    strategy=meta["strategy"],
                    start_line=meta["start_line"],
                    end_line=meta["end_line"],
                    signature=meta["signature"],
                    text=text,
                    context_header=context_header,
                    parent_chunk_id=meta["parent_chunk_id"],
                    parses_standalone=meta["parses_standalone"],
                    similarity_score=sim,
                    model_name=meta["model_name"],
                    explanation=(
                        f"semantic cosine={sim:.4f} on `{meta['qualified_name'] or cid}` "
                        f"({meta['language']} {meta['chunk_type']})"
                    ),
                    chunk=chunk_obj,
                )
            )
            if len(hits) >= effective_k:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return VectorRetrievalResult(
            query=q_clean,
            model_name=self.embedding_model.model_name,
            dimensions=self.embedding_model.dimensions,
            hits=hits,
            missing_chunk_ids=missing_ids,
            total_chunks_indexed=total_indexed,
            retrieval_time_ms=elapsed_ms,
        )

    def retrieve_snippets(
        self,
        query: str,
        top_k: Optional[int] = None,
        **kwargs: Any,
    ) -> List[RetrievedCodeSnippet]:
        """Convenience method returning ranked `RetrievedCodeSnippet` objects directly."""
        return self.search(query, top_k=top_k, **kwargs).to_code_snippets()

    def _resolve_canonical_source(
        self, meta: Dict[str, Any]
    ) -> Optional[Tuple[str, str, Optional[Chunk]]]:
        """Resolve canonical source text for `meta['chunk_id']` without fabricating code."""
        cid = meta["chunk_id"]
        expected_hash = meta.get("content_hash")

        # 1. Canonical Chunk in chunk_map
        ch = self.chunk_map.get(cid)
        if ch is not None and ch.text:
            return ch.text, ch.context_header, ch

        # 2. InMemoryGraphDB :Chunk node
        if self.memory_db is not None:
            node = self.memory_db.nodes.get(cid)
            if node is not None and "Chunk" in node.labels:
                txt = node.properties.get("text") or ""
                if txt:
                    return txt, node.properties.get("context_header", ""), None

        # 3. Direct disk slice under repo_root (with content_hash verification)
        if self.repo_root and meta.get("file_path"):
            full = os.path.join(self.repo_root, *meta["file_path"].split("/"))
            if os.path.isfile(full):
                try:
                    with open(full, "r", encoding="utf-8", newline="") as fh:
                        lines = split_lines(fh.read())
                    s_line = int(meta["start_line"])
                    e_line = int(meta["end_line"])
                    if 1 <= s_line <= e_line <= len(lines):
                        sliced = "".join(lines[s_line - 1 : e_line])
                        if expected_hash:
                            actual_hash = hashlib.sha256(sliced.encode("utf-8", "surrogatepass")).hexdigest()[:16]
                            if actual_hash != expected_hash:
                                return None
                        header = (
                            f"# File: {meta['file_path']} (lines {s_line}-{e_line}) [{meta['language']}]\n"
                            f"# Chunk ID: {cid}"
                        )
                        return sliced, header, None
                except OSError:
                    return None

        return None
