"""Phase 8.1: Backend Application Service & FastAPI Web Server (`web_service.py`).

Connects the existing multilingual GraphRAG pipeline (`index_repository`, `Neo4jIngestor`,
`KeywordRetriever`, `VectorRetriever`, `HybridRetrievalOrchestrator`, and
`GroundedAnswerGenerator`) to both:
1. A thread-safe Python backend controller (`GraphRAGWebBackend`) that can be used
   in-process by Streamlit or via HTTP.
2. A FastAPI application (`create_app()`, `app`) exposing:
   - `GET  /api/status`            : System, database, LLM readiness (no secrets), and repository state.
   - `POST /api/repository/index`  : Validate and index/synchronize a local repository directory.
   - `GET  /api/repository/status` : Current repository indexing state and telemetry.
   - `POST /api/query`             : Submit a natural-language question against the active repository.
   - `POST /api/conversation/clear`: Clear the server-side conversation history.
   - `GET  /`                      : Built-in zero-dependency HTML/JS web interface with the 3-section layout.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import html
import json
import logging
import os
import threading
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from .answer_generator import (
    ConversationTurn,
    GenerationResult,
    GroundedAnswerGenerator,
    LLMAuthenticationError,
    LLMConfig,
    LLMConfigurationError,
    LLMEmptyResponseError,
    LLMError,
    LLMHttpTransport,
    LLMInvalidRequestError,
    LLMProviderError,
    LLMRateLimitError,
    LLMTimeoutError,
    list_ollama_models,
    redact_secrets,
)
from .code_retriever import RetrievedCodeSnippet
from .config import ChunkerConfig, DEFAULT_EXCLUDE_DIRS, DiscoveryConfig
from .hybrid_orchestrator import (
    ClassifiedGraphEdge,
    HybridOrchestratorConfig,
    HybridQueryContext,
    HybridRetrievalOrchestrator,
    RelationshipConfidence,
    SelectionConfig,
)
from .keyword_retriever import KeywordRetriever
from .models import RepositoryIndex
from .neo4j_ingestor import IngestionResult, Neo4jConfig, Neo4jIngestor
from .query_understanding import QueryValidationError
from .repository import discover_source_files, index_repository
from .vector_retriever import VectorIndexStats, VectorRetriever

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# 1. SUGGESTED EXAMPLE QUESTIONS & DATA MODELS
# ════════════════════════════════════════════════════════════════════════════

SUGGESTED_QUESTIONS: Tuple[str, ...] = (
    "Explain the architecture of this project.",
    "Where is authentication implemented?",
    "How does a request flow through the application?",
    "Which functions call this method?",
    "What could cause this function to fail?",
    "How are errors handled across these modules?",
)

MAX_EXCERPT_CHARS: int = 2400


class RepositoryValidationError(ValueError):
    """Raised when a user-supplied repository path is missing, not a directory, or contains no code."""


class DuplicateOperationError(RuntimeError):
    """Raised when an indexing or query request is triggered while another is already in progress."""


class RepositoryNotReadyError(RuntimeError):
    """Raised when a question is submitted before a repository has been indexed."""


@dataclass
class SourceReferenceView:
    """Normalized source-code evidence item formatted for UI display."""

    chunk_id: str
    file_path: str
    symbol_name: Optional[str]
    qualified_name: Optional[str]
    language: str
    chunk_type: str
    strategy: str
    start_line: int
    end_line: int
    line_range: str
    signature: Optional[str]
    excerpt: str
    excerpt_truncated: bool
    score: float
    rrf_score: float
    origin: str
    retrieval_sources: List[str] = field(default_factory=list)
    retrieval_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GraphRelationshipView:
    """Normalized graph relationship formatted for UI display."""

    source_name: str
    rel_type: str
    target_name: str
    file_path: str
    line: int
    confidence: str
    uncertainty_reason: Optional[str] = None
    formatted: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RepositoryStatusView:
    """Current state of the loaded/indexed repository."""

    status: str = "unloaded"   # "unloaded" | "indexing" | "ready" | "error"
    repo_name: Optional[str] = None
    repo_path: Optional[str] = None
    files_indexed: int = 0
    entities_count: int = 0
    chunks_count: int = 0
    edges_count: int = 0
    languages: Dict[str, int] = field(default_factory=dict)
    incremental_supported: bool = True
    files_ingested: int = 0
    files_skipped_unchanged: int = 0
    files_updated_or_pruned: int = 0
    vector_chunks_added: int = 0
    vector_chunks_updated: int = 0
    vector_chunks_skipped: int = 0
    indexing_duration_ms: float = 0.0
    index_run_count: int = 0
    last_error: Optional[str] = None
    issues_count: int = 0

    @property
    def is_ready(self) -> bool:
        return self.status == "ready"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["is_ready"] = self.is_ready
        d["indexing_duration_ms"] = round(self.indexing_duration_ms, 2)
        return d


@dataclass
class QueryResponseView:
    """Complete response returned to the frontend for a submitted question."""

    ok: bool
    question: str
    answer: Optional[str]
    error: Optional[str] = None
    error_type: Optional[str] = None
    status_code: int = 200
    repo_name: Optional[str] = None
    repo_path: Optional[str] = None
    interpreted_intent: Optional[str] = None
    sub_intent: Optional[str] = None
    retrieval_confidence: str = "high"
    insufficient_evidence: bool = False
    sources: List[SourceReferenceView] = field(default_factory=list)
    confirmed_relationships: List[GraphRelationshipView] = field(default_factory=list)
    uncertain_relationships: List[GraphRelationshipView] = field(default_factory=list)
    dependency_paths: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    llm_model: Optional[str] = None
    llm_provider: Optional[str] = None
    usage: Optional[Dict[str, Any]] = None
    metrics: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "question": self.question,
            "answer": self.answer,
            "error": self.error,
            "error_type": self.error_type,
            "status_code": self.status_code,
            "repo_name": self.repo_name,
            "repo_path": self.repo_path,
            "interpreted_intent": self.interpreted_intent,
            "sub_intent": self.sub_intent,
            "retrieval_confidence": self.retrieval_confidence,
            "insufficient_evidence": self.insufficient_evidence,
            "sources": [s.to_dict() for s in self.sources],
            "confirmed_relationships": [r.to_dict() for r in self.confirmed_relationships],
            "uncertain_relationships": [r.to_dict() for r in self.uncertain_relationships],
            "dependency_paths": list(self.dependency_paths),
            "warnings": list(self.warnings),
            "llm_model": self.llm_model,
            "llm_provider": self.llm_provider,
            "usage": self.usage,
            "metrics": self.metrics,
        }


# ════════════════════════════════════════════════════════════════════════════
# 2. PATH VALIDATION & SOURCE EVIDENCE CONVERSION
# ════════════════════════════════════════════════════════════════════════════

def validate_repository_path(
    raw_path: str,
    *,
    allowed_base_dirs: Optional[Sequence[str]] = None,
    discovery_config: Optional[DiscoveryConfig] = None,
) -> Tuple[str, List[str]]:
    """Validate that `raw_path` exists, is a local directory, is safe, and contains recognizable source files.

    Returns `(resolved_abs_path, discovered_relative_files)` or raises `RepositoryValidationError`.
    """
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise RepositoryValidationError("Please enter a non-empty local repository directory path.")

    cleaned = raw_path.replace("\x00", "").strip()
    expanded = os.path.expanduser(cleaned)
    abs_path = os.path.abspath(expanded)
    real_path = os.path.realpath(abs_path)

    if not os.path.exists(real_path):
        raise RepositoryValidationError(f"Repository path does not exist: {cleaned}")
    if not os.path.isdir(real_path):
        raise RepositoryValidationError(f"Path is not a directory: {cleaned}")

    # Prevent indexing filesystem root (`/`, `C:\`) or sensitive OS system directories
    drive, tail = os.path.splitdrive(real_path)
    if tail in ("/", "\\", ""):
        raise RepositoryValidationError("Refusing to index the filesystem root directory.")
    normalized_posix = real_path.replace("\\", "/").rstrip("/")
    if normalized_posix in ("/etc", "/proc", "/sys", "/dev", "/root", "/boot", "/var/run"):
        raise RepositoryValidationError(f"Refusing to index restricted system directory: {cleaned}")

    if allowed_base_dirs:
        allowed_reals = [os.path.realpath(os.path.abspath(b)) for b in allowed_base_dirs]
        if not any(
            real_path == base or real_path.startswith(base.rstrip(os.sep) + os.sep)
            for base in allowed_reals
        ):
            raise RepositoryValidationError(
                "Repository path is outside the allowed workspace directories."
            )

    cfg = discovery_config or DiscoveryConfig()
    try:
        files = discover_source_files(real_path, cfg)
    except Exception as exc:
        raise RepositoryValidationError(f"Failed to scan directory '{cleaned}': {exc}") from exc

    if not files:
        raise RepositoryValidationError(
            f"No supported source-code files were found in '{cleaned}' "
            "(after excluding .git, virtual environments, node_modules, and build directories)."
        )

    return real_path, files


def _build_source_views(
    context: HybridQueryContext,
    max_excerpt_chars: int = MAX_EXCERPT_CHARS,
) -> List[SourceReferenceView]:
    """Convert `context.snippets` and `context.candidate_provenance` into `SourceReferenceView` items."""
    views: List[SourceReferenceView] = []
    prov_map = getattr(context, "candidate_provenance", {}) or {}

    for snip in context.snippets:
        prov = prov_map.get(snip.chunk_id, {})
        origin = str(prov.get("origin_label") or "graph")
        sources_list = list(prov.get("retrieval_sources") or [origin])
        rrf_val = float(prov.get("rrf_score") or 0.0)

        raw_text = snip.text.rstrip()
        truncated = False
        if len(raw_text) > max_excerpt_chars:
            lines = raw_text.splitlines()
            kept: List[str] = []
            chars = 0
            for ln in lines:
                if chars + len(ln) + 1 > max_excerpt_chars and kept:
                    truncated = True
                    break
                kept.append(ln)
                chars += len(ln) + 1
            excerpt = "\n".join(kept) + ("\n# ... [excerpt truncated for display] ..." if truncated else "")
        else:
            excerpt = raw_text

        short_sym = snip.qualified_name.split(".")[-1] if snip.qualified_name else None
        views.append(
            SourceReferenceView(
                chunk_id=snip.chunk_id,
                file_path=snip.file_path,
                symbol_name=short_sym,
                qualified_name=snip.qualified_name,
                language=snip.language,
                chunk_type=snip.chunk_type,
                strategy=snip.strategy,
                start_line=snip.start_line,
                end_line=snip.end_line,
                line_range=f"L{snip.start_line}-L{snip.end_line}",
                signature=snip.signature,
                excerpt=excerpt,
                excerpt_truncated=truncated,
                score=round(float(snip.relevance_score), 4),
                rrf_score=round(rrf_val, 5),
                origin=origin,
                retrieval_sources=sources_list,
                retrieval_reasons=list(snip.retrieval_reasons),
            )
        )
    return views


def _build_relationship_views(
    edges: Sequence[ClassifiedGraphEdge],
) -> List[GraphRelationshipView]:
    out: List[GraphRelationshipView] = []
    for ce in edges[:30]:
        out.append(
            GraphRelationshipView(
                source_name=ce.edge.source_name,
                rel_type=ce.edge.rel_type,
                target_name=ce.edge.target_name,
                file_path=ce.edge.file_path,
                line=ce.edge.line,
                confidence=ce.confidence.value,
                uncertainty_reason=ce.uncertainty_reason,
                formatted=ce.format_readable(),
            )
        )
    return out


# ════════════════════════════════════════════════════════════════════════════
# 3. STATEFUL BACKEND CONTROLLER (`GraphRAGWebBackend`)
# ════════════════════════════════════════════════════════════════════════════

class GraphRAGWebBackend:
    """Thread-safe backend service managing repository indexing state and hybrid Q&A.

    Key guarantees:
    - Caches the indexed `RepositoryIndex`, `Neo4jIngestor` (in-memory or live Bolt),
      `KeywordRetriever`, `VectorRetriever`, and `HybridRetrievalOrchestrator` across
      questions so repeated questions never re-index the repository.
    - When `load_or_sync_repository()` is called on an already-loaded repository path
      with `incremental=True`, reuses the existing `Neo4jIngestor` and `VectorRetriever`
      to perform true incremental diffing (`files_skipped_unchanged`, `chunks_skipped_unchanged`).
    - Guards against duplicate concurrent indexing or duplicate in-flight queries.
    - Never exposes `LLM_API_KEY` in any status or query response.
    """

    def __init__(
        self,
        *,
        llm_config: Optional[LLMConfig] = None,
        llm_transport: Optional[LLMHttpTransport] = None,
        allowed_base_dirs: Optional[Sequence[str]] = None,
        discovery_config: Optional[DiscoveryConfig] = None,
        chunker_config: Optional[ChunkerConfig] = None,
        orchestrator_config: Optional[HybridOrchestratorConfig] = None,
    ) -> None:
        self._llm_config = llm_config
        self._llm_transport = llm_transport
        self.allowed_base_dirs = allowed_base_dirs
        self.discovery_config = discovery_config or DiscoveryConfig()
        self.chunker_config = chunker_config or ChunkerConfig(
            max_chunk_size=4000,
            split_classes_into_methods=True,
        )
        self.orchestrator_config = orchestrator_config or HybridOrchestratorConfig()

        self._index_lock = threading.Lock()
        self._query_lock = threading.Lock()
        self._is_indexing = False
        self._is_querying = False

        self.repo_status = RepositoryStatusView()
        self.repository_index: Optional[RepositoryIndex] = None
        self.ingestor: Optional[Neo4jIngestor] = None
        self.keyword_retriever: Optional[KeywordRetriever] = None
        self.vector_retriever: Optional[VectorRetriever] = None
        self.orchestrator: Optional[HybridRetrievalOrchestrator] = None
        self.conversation_history: List[ConversationTurn] = []
        self.qa_history: List[QueryResponseView] = []

    def _resolve_llm_config(self) -> LLMConfig:
        if self._llm_config is not None:
            return self._llm_config
        return LLMConfig.from_env()

    def configure_llm(
        self,
        *,
        provider: str,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Switch the active LLM provider/model at runtime (e.g. to local `ollama` or a hosted API).

        Never accepts or exposes raw API keys over the web interface; cloud API keys are still
        read strictly from the backend environment / `.env`.
        """
        base_cfg = self._llm_config if self._llm_config is not None else None
        existing_key = base_cfg.api_key if (base_cfg and base_cfg.has_valid_api_key) else None
        new_cfg = LLMConfig.from_env(
            provider=provider,
            model=model if (model and model.strip()) else None,
            base_url=base_url if (base_url and base_url.strip()) else None,
            api_key=existing_key,
        )
        self._llm_config = new_cfg
        return self.get_system_status()["llm"]

    def get_system_status(self) -> Dict[str, Any]:
        """Return overall application, LLM configuration readiness (redacted), and repository status."""
        try:
            llm_cfg = self._resolve_llm_config()
            llm_ready = llm_cfg.is_configured
            key_status = (
                "not_required_local_ollama"
                if not llm_cfg.requires_api_key
                else ("configured" if llm_cfg.has_valid_api_key else "missing_or_placeholder")
            )
            llm_info = {
                "configured": llm_ready,
                "provider": llm_cfg.provider,
                "model": llm_cfg.model,
                "base_url": llm_cfg.base_url,
                "requires_api_key": llm_cfg.requires_api_key,
                "is_local_ollama": (llm_cfg.provider == "ollama"),
                "api_key_status": key_status,
            }
        except LLMConfigurationError as exc:
            llm_info = {
                "configured": False,
                "provider": "unknown",
                "model": "unknown",
                "base_url": "",
                "api_key_status": "invalid_configuration",
                "configuration_error": redact_secrets(str(exc)),
            }

        return {
            "status": "ok",
            "is_indexing": self._is_indexing,
            "is_querying": self._is_querying,
            "llm": llm_info,
            "repository": self.repo_status.to_dict(),
            "suggested_questions": list(SUGGESTED_QUESTIONS),
            "conversation_turns": len(self.conversation_history),
        }

    def get_repository_status(self) -> RepositoryStatusView:
        return self.repo_status

    def load_or_sync_repository(
        self,
        repo_path: str,
        *,
        source_roots: Optional[Sequence[str]] = None,
        split_classes_into_methods: bool = True,
        incremental: bool = True,
    ) -> RepositoryStatusView:
        """Validate and index (or incrementally synchronize) a local source-code repository."""
        if not self._index_lock.acquire(blocking=False):
            raise DuplicateOperationError(
                "Repository indexing is already in progress. Please wait for it to finish."
            )

        t0 = time.perf_counter()
        self._is_indexing = True
        prev_path = self.repo_status.repo_path
        prev_runs = self.repo_status.index_run_count

        try:
            disc_cfg = DiscoveryConfig(
                exclude_dirs=self.discovery_config.exclude_dirs,
                extra_exclude_dirs=self.discovery_config.extra_exclude_dirs,
                exclude_globs=self.discovery_config.exclude_globs,
                detect_virtualenvs=True,
                follow_symlinks=False,
                suffixes=self.discovery_config.suffixes,
                source_roots=tuple(source_roots) if source_roots is not None else self.discovery_config.source_roots,
                max_file_bytes=self.discovery_config.max_file_bytes,
            )
            chk_cfg = ChunkerConfig(
                max_chunk_size=self.chunker_config.max_chunk_size,
                include_leading_comments=self.chunker_config.include_leading_comments,
                split_classes_into_methods=split_classes_into_methods,
            )

            resolved_path, _ = validate_repository_path(
                repo_path,
                allowed_base_dirs=self.allowed_base_dirs,
                discovery_config=disc_cfg,
            )
            repo_name = os.path.basename(resolved_path.rstrip("/\\")) or "repository"

            self.repo_status = RepositoryStatusView(
                status="indexing",
                repo_name=repo_name,
                repo_path=resolved_path,
                index_run_count=prev_runs,
            )

            # 1. Parse and chunk repository using existing Phase 1 pipeline
            new_index = index_repository(resolved_path, discovery=disc_cfg, chunker=chk_cfg)
            if not new_index.files:
                raise RepositoryValidationError(
                    f"No valid source files could be indexed in '{resolved_path}'."
                )

            same_repo = bool(
                incremental
                and prev_path == resolved_path
                and self.ingestor is not None
                and self.vector_retriever is not None
            )

            # 2. Ingest into Neo4j / InMemoryGraphDB (incremental when synchronizing same repo)
            neo_cfg = Neo4jConfig(repo_id=f"repo::{repo_name}", repo_name=repo_name)
            if not same_repo or self.ingestor is None:
                self.ingestor = Neo4jIngestor.in_memory(neo_cfg)
                ing_result: IngestionResult = self.ingestor.ingest(new_index, incremental=False)
            else:
                ing_result = self.ingestor.ingest(new_index, incremental=True)

            # 3. Build / update KeywordRetriever (BM25F)
            self.keyword_retriever = KeywordRetriever(
                repository_index=new_index,
                memory_db=self.ingestor.memory_db,
            )

            # 4. Build / incrementally update VectorRetriever
            if not same_repo or self.vector_retriever is None:
                self.vector_retriever = VectorRetriever(
                    repository_index=new_index,
                    memory_db=self.ingestor.memory_db,
                    repo_root=resolved_path,
                    auto_index=False,
                )
                vec_stats: VectorIndexStats = self.vector_retriever.index_repository(
                    new_index, incremental=False
                )
            else:
                self.vector_retriever.attach_source_catalog(
                    repository_index=new_index,
                    memory_db=self.ingestor.memory_db,
                    repo_root=resolved_path,
                )
                vec_stats = self.vector_retriever.index_repository(new_index, incremental=True)

            # 5. Wire HybridRetrievalOrchestrator
            self.repository_index = new_index
            self.orchestrator = HybridRetrievalOrchestrator(
                memory_db=self.ingestor.memory_db,
                repository_index=new_index,
                repo_root=resolved_path,
                keyword_retriever=self.keyword_retriever,
                vector_retriever=self.vector_retriever,
                config=self.orchestrator_config,
            )

            # Reset conversation if user switched to a different repository
            if prev_path != resolved_path:
                self.conversation_history.clear()
                self.qa_history.clear()

            lang_counts: Dict[str, int] = {}
            for m in new_index.modules:
                lang_counts[m.language] = lang_counts.get(m.language, 0) + 1

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.repo_status = RepositoryStatusView(
                status="ready",
                repo_name=repo_name,
                repo_path=resolved_path,
                files_indexed=len(new_index.files),
                entities_count=len(new_index.entities),
                chunks_count=len(new_index.chunks),
                edges_count=len(new_index.edges),
                languages=dict(sorted(lang_counts.items())),
                incremental_supported=True,
                files_ingested=ing_result.files_ingested,
                files_skipped_unchanged=ing_result.files_skipped_unchanged,
                files_updated_or_pruned=ing_result.files_deleted_or_updated,
                vector_chunks_added=vec_stats.chunks_added,
                vector_chunks_updated=vec_stats.chunks_updated,
                vector_chunks_skipped=vec_stats.chunks_skipped_unchanged,
                indexing_duration_ms=elapsed_ms,
                index_run_count=prev_runs + 1,
                last_error=None,
                issues_count=len(new_index.issues),
            )
            logger.info(
                "Indexed repository %s (%s): files=%d entities=%d chunks=%d edges=%d ms=%.2f",
                repo_name,
                resolved_path,
                self.repo_status.files_indexed,
                self.repo_status.entities_count,
                self.repo_status.chunks_count,
                self.repo_status.edges_count,
                elapsed_ms,
            )
            return self.repo_status

        except RepositoryValidationError as exc:
            self.repo_status = RepositoryStatusView(
                status="error" if self.orchestrator is None else "ready",
                repo_name=self.repo_status.repo_name if self.orchestrator else None,
                repo_path=self.repo_status.repo_path if self.orchestrator else repo_path,
                files_indexed=self.repo_status.files_indexed if self.orchestrator else 0,
                entities_count=self.repo_status.entities_count if self.orchestrator else 0,
                chunks_count=self.repo_status.chunks_count if self.orchestrator else 0,
                edges_count=self.repo_status.edges_count if self.orchestrator else 0,
                languages=self.repo_status.languages if self.orchestrator else {},
                index_run_count=prev_runs,
                last_error=str(exc),
            )
            raise
        except Exception as exc:
            clean_err = redact_secrets(f"Indexing failed ({type(exc).__name__}): {exc}")
            self.repo_status = RepositoryStatusView(
                status="error",
                repo_name=os.path.basename(repo_path.rstrip("/\\")) or None,
                repo_path=repo_path,
                index_run_count=prev_runs,
                last_error=clean_err,
            )
            raise RuntimeError(clean_err) from exc
        finally:
            self._is_indexing = False
            self._index_lock.release()

    def retrieve_only(self, question: str) -> QueryResponseView:
        """Run fast hybrid retrieval (Graph + BM25F + Vector + RRF) and return source evidence immediately without calling the LLM."""
        if self._is_indexing:
            raise DuplicateOperationError(
                "Repository indexing is currently in progress. Please wait until indexing completes."
            )
        if not self.repo_status.is_ready or self.orchestrator is None:
            raise RepositoryNotReadyError(
                "No repository is loaded yet. Please select and index a local repository first."
            )
        if not isinstance(question, str) or not question.strip():
            raise QueryValidationError("Please enter a non-empty question.")

        q_clean = question.strip()
        ctx: HybridQueryContext = self.orchestrator.retrieve(q_clean)
        sources = _build_source_views(ctx)
        confirmed_views = _build_relationship_views(ctx.confirmed_relationships)
        uncertain_views = _build_relationship_views(ctx.uncertain_relationships)
        dep_paths = [p.summary for p in ctx.graph_paths[:15]]
        sub_intent_val = ctx.hybrid_plan.sub_intent.value if ctx.hybrid_plan else None

        return QueryResponseView(
            ok=True,
            question=q_clean,
            answer=None,
            error=None,
            error_type=None,
            status_code=200,
            repo_name=self.repo_status.repo_name,
            repo_path=self.repo_status.repo_path,
            interpreted_intent=ctx.query_spec.intent.value,
            sub_intent=sub_intent_val,
            retrieval_confidence=ctx.retrieval_confidence,
            insufficient_evidence=bool(not sources),
            sources=sources,
            confirmed_relationships=confirmed_views,
            uncertain_relationships=uncertain_views,
            dependency_paths=dep_paths,
            warnings=list(ctx.limitations),
            llm_model=None,
            llm_provider=None,
            usage=None,
            metrics=ctx.metrics.to_dict(),
        )

    def ask_question(
        self,
        question: str,
        *,
        conversation_history: Optional[Sequence[Union[ConversationTurn, Dict[str, str]]]] = None,
    ) -> QueryResponseView:
        """Run hybrid retrieval + grounded LLM answer generation against the active repository.

        Never re-indexes the repository on questions. Preserves previous conversation history
        when a request fails, and always returns retrieved source references even if the
        hosted LLM call fails or `LLM_API_KEY` is not yet configured.
        """
        if self._is_indexing:
            raise DuplicateOperationError(
                "Repository indexing is currently in progress. Please wait until indexing completes."
            )
        if not self.repo_status.is_ready or self.orchestrator is None:
            raise RepositoryNotReadyError(
                "No repository is loaded yet. Please select and index a local repository first."
            )
        if not isinstance(question, str) or not question.strip():
            raise QueryValidationError("Please enter a non-empty question.")

        if not self._query_lock.acquire(blocking=False):
            raise DuplicateOperationError(
                "Another question is already being processed. Please wait for the current request to complete."
            )

        q_clean = question.strip()
        self._is_querying = True
        try:
            # Step 1: Execute Hybrid Retrieval (Graph + Keyword BM25F + Vector + RRF + Expansion)
            ctx: HybridQueryContext = self.orchestrator.retrieve(q_clean)
            sources = _build_source_views(ctx)
            confirmed_views = _build_relationship_views(ctx.confirmed_relationships)
            uncertain_views = _build_relationship_views(ctx.uncertain_relationships)
            dep_paths = [p.summary for p in ctx.graph_paths[:15]]
            sub_intent_val = ctx.hybrid_plan.sub_intent.value if ctx.hybrid_plan else None

            # Step 2: Execute Hosted LLM Answer Generation
            llm_cfg = self._resolve_llm_config()
            generator = GroundedAnswerGenerator(
                config=llm_cfg,
                transport=self._llm_transport,
            )
            effective_history = (
                conversation_history if conversation_history is not None else self.conversation_history
            )
            gen_result: GenerationResult = generator.generate(
                ctx,
                conversation_history=effective_history,
            )

            # Append successful turn to conversation history
            self.conversation_history.append(ConversationTurn(role="user", content=q_clean))
            self.conversation_history.append(ConversationTurn(role="assistant", content=gen_result.answer))

            resp = QueryResponseView(
                ok=True,
                question=q_clean,
                answer=gen_result.answer,
                error=None,
                error_type=None,
                status_code=200,
                repo_name=self.repo_status.repo_name,
                repo_path=self.repo_status.repo_path,
                interpreted_intent=ctx.query_spec.intent.value,
                sub_intent=sub_intent_val,
                retrieval_confidence=ctx.retrieval_confidence,
                insufficient_evidence=gen_result.insufficient_evidence,
                sources=sources,
                confirmed_relationships=confirmed_views,
                uncertain_relationships=uncertain_views,
                dependency_paths=dep_paths,
                warnings=list(gen_result.warnings),
                llm_model=gen_result.model,
                llm_provider=gen_result.provider,
                usage=gen_result.usage.to_dict() if gen_result.usage else None,
                metrics=ctx.metrics.to_dict(),
            )
            self.qa_history.append(resp)
            return resp

        except LLMError as llm_err:
            # Map LLM errors to appropriate HTTP status codes while preserving retrieved sources
            status_map = {
                LLMConfigurationError: 503,
                LLMAuthenticationError: 401,
                LLMRateLimitError: 429,
                LLMTimeoutError: 504,
                LLMInvalidRequestError: 400,
                LLMEmptyResponseError: 502,
                LLMProviderError: 502,
            }
            http_code = llm_err.status_code or status_map.get(type(llm_err), 502)
            clean_msg = redact_secrets(str(llm_err))
            return QueryResponseView(
                ok=False,
                question=q_clean,
                answer=None,
                error=clean_msg,
                error_type=type(llm_err).__name__,
                status_code=http_code,
                repo_name=self.repo_status.repo_name,
                repo_path=self.repo_status.repo_path,
                interpreted_intent=ctx.query_spec.intent.value if "ctx" in locals() else None,
                sub_intent=sub_intent_val if "sub_intent_val" in locals() else None,
                retrieval_confidence=ctx.retrieval_confidence if "ctx" in locals() else "unknown",
                insufficient_evidence=bool(not sources) if "sources" in locals() else True,
                sources=sources if "sources" in locals() else [],
                confirmed_relationships=confirmed_views if "confirmed_views" in locals() else [],
                uncertain_relationships=uncertain_views if "uncertain_views" in locals() else [],
                dependency_paths=dep_paths if "dep_paths" in locals() else [],
                warnings=list(ctx.limitations) if "ctx" in locals() else [],
                llm_model=self._llm_config.model if self._llm_config else None,
                llm_provider=self._llm_config.provider if self._llm_config else None,
                usage=None,
                metrics=ctx.metrics.to_dict() if "ctx" in locals() else None,
            )
        except Exception as exc:
            clean_msg = redact_secrets(f"Failed to process question ({type(exc).__name__}): {exc}")
            return QueryResponseView(
                ok=False,
                question=q_clean,
                answer=None,
                error=clean_msg,
                error_type=type(exc).__name__,
                status_code=500,
                repo_name=self.repo_status.repo_name,
                repo_path=self.repo_status.repo_path,
            )
        finally:
            self._is_querying = False
            self._query_lock.release()

    def clear_conversation(self) -> None:
        """Clear the active conversation history without unloading the indexed repository."""
        self.conversation_history.clear()
        self.qa_history.clear()


# ════════════════════════════════════════════════════════════════════════════
# 4. FASTAPI APPLICATION & BUILT-IN HTML WEB INTERFACE
# ════════════════════════════════════════════════════════════════════════════

_BUILTIN_HTML_UI = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Multilingual GraphRAG Codebase Assistant</title>
  <style>
    :root {
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #475569;
      --primary: #2563eb;
      --primary-hover: #1d4ed8;
      --success-bg: #ecfdf5;
      --success-text: #065f46;
      --error-bg: #fef2f2;
      --error-text: #991b1b;
      --warn-bg: #fffbeb;
      --warn-text: #92400e;
      --code-bg: #0f172a;
      --code-text: #f8fafc;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    .container {
      max-width: 1060px;
      margin: 0 auto;
      padding: 24px 16px 48px;
    }
    header {
      margin-bottom: 20px;
      border-bottom: 1px solid var(--border);
      padding-bottom: 12px;
    }
    header h1 { margin: 0 0 4px 0; font-size: 1.5rem; }
    header p { margin: 0; color: var(--muted); font-size: 0.95rem; }
    .section-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 18px 20px;
      margin-bottom: 20px;
    }
    .section-card h2 {
      margin: 0 0 12px 0;
      font-size: 1.15rem;
    }
    .row {
      display: flex;
      gap: 10px;
      align-items: center;
      flex-wrap: wrap;
    }
    input[type="text"], textarea {
      width: 100%;
      padding: 9px 12px;
      border: 1px solid #cbd5e1;
      border-radius: 6px;
      font-size: 0.95rem;
      font-family: inherit;
    }
    textarea { min-height: 88px; resize: vertical; }
    button {
      background: var(--primary);
      color: #fff;
      border: none;
      border-radius: 6px;
      padding: 9px 16px;
      font-size: 0.92rem;
      font-weight: 600;
      cursor: pointer;
    }
    button:hover:not(:disabled) { background: var(--primary-hover); }
    button:disabled { opacity: 0.55; cursor: not-allowed; }
    button.secondary {
      background: #e2e8f0;
      color: #1e293b;
      font-weight: 500;
    }
    button.secondary:hover:not(:disabled) { background: #cbd5e1; }
    .suggestions {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin: 10px 0 12px;
    }
    .suggestion-chip {
      background: #f1f5f9;
      color: #1e293b;
      border: 1px solid #cbd5e1;
      border-radius: 16px;
      padding: 5px 11px;
      font-size: 0.83rem;
      cursor: pointer;
    }
    .suggestion-chip:hover { background: #e2e8f0; }
    .banner {
      padding: 10px 14px;
      border-radius: 6px;
      font-size: 0.9rem;
      margin-top: 10px;
    }
    .banner.info { background: #eff6ff; color: #1e40af; border: 1px solid #bfdbfe; }
    .banner.success { background: var(--success-bg); color: var(--success-text); border: 1px solid #a7f3d0; }
    .banner.error { background: var(--error-bg); color: var(--error-text); border: 1px solid #fecaca; }
    .banner.warn { background: var(--warn-bg); color: var(--warn-text); border: 1px solid #fde68a; }
    .answer-box {
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 14px 16px;
      white-space: pre-wrap;
      margin-bottom: 16px;
    }
    details.source-item {
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 8px 12px;
      margin-bottom: 8px;
      background: #fff;
    }
    details.source-item summary {
      cursor: pointer;
      font-weight: 600;
      font-size: 0.92rem;
    }
    pre.code-excerpt {
      background: var(--code-bg);
      color: var(--code-text);
      padding: 12px;
      border-radius: 6px;
      overflow-x: auto;
      font-size: 0.85rem;
      margin: 8px 0 0;
    }
    .meta-line {
      font-size: 0.82rem;
      color: var(--muted);
      margin-top: 4px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <h1>Multilingual GraphRAG Codebase Assistant</h1>
      <p>Load a local repository, index its syntax-aware code chunks and Neo4j property graph, and ask grounded natural-language questions.</p>
    </header>

    <!-- 0. LLM / Local Ollama Runtime Bar -->
    <section class="section-card" id="llm-section">
      <h2>LLM Runtime (Local Ollama or Hosted API)</h2>
      <div class="row">
        <div style="min-width: 180px;">
          <label class="meta-line" for="llm-provider-select">Provider</label>
          <select id="llm-provider-select" onchange="onProviderChange()" style="width:100%; padding:8px 10px; border:1px solid #cbd5e1; border-radius:6px; font-size:0.95rem;">
            <option value="ollama">ollama (Local Machine — No API Key)</option>
            <option value="openai">openai (Hosted API)</option>
            <option value="anthropic">anthropic (Hosted API)</option>
            <option value="gemini">gemini (Hosted API)</option>
            <option value="openai_compatible">openai_compatible</option>
          </select>
        </div>
        <div style="flex: 1; min-width: 200px;">
          <label class="meta-line" for="llm-model-input">Model Name</label>
          <input type="text" id="llm-model-input" value="gemma3:4b" placeholder="gemma3:4b" />
        </div>
        <div style="flex: 1; min-width: 220px;">
          <label class="meta-line" for="llm-url-input">Endpoint Base URL</label>
          <input type="text" id="llm-url-input" value="http://localhost:11434" placeholder="http://localhost:11434" />
        </div>
        <div style="align-self: flex-end;">
          <button type="button" class="secondary" onclick="applyLlmConfig()">Apply LLM Settings</button>
        </div>
      </div>
      <div id="llm-status-banner" class="banner info" style="margin-top:10px;">
        Checking LLM configuration...
      </div>
    </section>

    <!-- 1. Repository Section -->
    <section class="section-card" id="repo-section">
      <h2>1. Repository Selection &amp; Indexing</h2>
      <div class="row">
        <div style="flex: 1; min-width: 260px;">
          <input type="text" id="repo-path-input" placeholder="/path/to/local/repository" />
        </div>
        <button id="load-repo-btn" onclick="indexRepository()">Load / Synchronize Repository</button>
      </div>
      <div id="repo-status-banner" class="banner info">
        No repository loaded. Enter a local repository directory path above and click <strong>Load / Synchronize Repository</strong>.
      </div>
    </section>

    <!-- 2. Question Section -->
    <section class="section-card" id="question-section">
      <h2>2. Ask a Question</h2>
      <div id="question-guard-msg" class="banner warn">
        Questions require a successfully indexed repository. Load a repository in Section 1 to enable questions.
      </div>
      <div style="margin-top: 10px;">
        <span class="meta-line">Suggested example questions (click to fill):</span>
        <div class="suggestions" id="suggestions-bar">
          <button type="button" class="suggestion-chip" onclick="fillQuestion('Explain the architecture of this project.')">Explain the architecture of this project.</button>
          <button type="button" class="suggestion-chip" onclick="fillQuestion('Where is authentication implemented?')">Where is authentication implemented?</button>
          <button type="button" class="suggestion-chip" onclick="fillQuestion('How does a request flow through the application?')">How does a request flow through the application?</button>
          <button type="button" class="suggestion-chip" onclick="fillQuestion('Which functions call this method?')">Which functions call this method?</button>
          <button type="button" class="suggestion-chip" onclick="fillQuestion('What could cause this function to fail?')">What could cause this function to fail?</button>
          <button type="button" class="suggestion-chip" onclick="fillQuestion('How are errors handled across these modules?')">How are errors handled across these modules?</button>
        </div>
        <textarea id="question-input" placeholder="Ask a question about the indexed repository..."></textarea>
        <div class="row" style="margin-top: 10px;">
          <button id="submit-question-btn" onclick="submitQuestion(false)" disabled>Submit Question (Retrieve + LLM Answer)</button>
          <button id="retrieve-only-btn" type="button" class="secondary" onclick="submitQuestion(true)" disabled>Retrieve Code Evidence Only (Instant)</button>
          <button type="button" class="secondary" onclick="clearQuestion()">Clear Question</button>
          <button type="button" class="secondary" onclick="clearConversation()">New Conversation</button>
        </div>
      </div>
    </section>

    <!-- 3. Answer & Source Evidence Section -->
    <section class="section-card" id="answer-section">
      <h2>3. Answer &amp; Supporting Source Evidence</h2>
      <div id="answer-status"></div>
      <div id="answer-container">
        <p class="meta-line">Submit a question above to view the grounded explanation and expandable source-code references.</p>
      </div>
      <div id="sources-container"></div>
    </section>
  </div>

  <script>
    let repoReady = false;
    let requestInFlight = false;

    function fillQuestion(text) {
      document.getElementById('question-input').value = text;
    }
    function clearQuestion() {
      document.getElementById('question-input').value = '';
    }
    async function clearConversation() {
      clearQuestion();
      await fetch('/api/conversation/clear', { method: 'POST' });
      document.getElementById('answer-status').innerHTML = '';
      document.getElementById('answer-container').innerHTML = '<p class="meta-line">Conversation cleared. Ask a new question above.</p>';
      document.getElementById('sources-container').innerHTML = '';
    }
    function updateButtons() {
      document.getElementById('load-repo-btn').disabled = requestInFlight;
      document.getElementById('submit-question-btn').disabled = (!repoReady || requestInFlight);
      const roBtn = document.getElementById('retrieve-only-btn');
      if (roBtn) roBtn.disabled = (!repoReady || requestInFlight);
      document.getElementById('question-guard-msg').style.display = repoReady ? 'none' : 'block';
    }
    async function refreshStatus() {
      try {
        const res = await fetch('/api/status');
        const data = await res.json();
        const r = data.repository || {};
        repoReady = Boolean(r.is_ready);
        if (r.repo_path && !document.getElementById('repo-path-input').value) {
          document.getElementById('repo-path-input').value = r.repo_path;
        }
        renderLlmBanner(data.llm);
        renderRepoBanner(r, data.llm);
        updateButtons();
      } catch (e) {}
    }
    function onProviderChange() {
      const prov = document.getElementById('llm-provider-select').value;
      const modelEl = document.getElementById('llm-model-input');
      const urlEl = document.getElementById('llm-url-input');
      if (prov === 'ollama') {
        modelEl.value = 'gemma3:4b';
        urlEl.value = 'http://localhost:11434';
      } else if (prov === 'openai' || prov === 'openai_compatible') {
        modelEl.value = 'gpt-4o-mini';
        urlEl.value = 'https://api.openai.com/v1';
      } else if (prov === 'anthropic') {
        modelEl.value = 'claude-3-5-sonnet-latest';
        urlEl.value = 'https://api.anthropic.com/v1';
      } else if (prov === 'gemini') {
        modelEl.value = 'gemini-2.5-flash';
        urlEl.value = 'https://generativelanguage.googleapis.com/v1beta';
      }
    }
    function renderLlmBanner(llm) {
      if (!llm) return;
      const sel = document.getElementById('llm-provider-select');
      const modelEl = document.getElementById('llm-model-input');
      const urlEl = document.getElementById('llm-url-input');
      const banner = document.getElementById('llm-status-banner');
      if (!modelEl.dataset.edited) {
        if (llm.provider && (llm.configured || llm.provider === 'ollama')) {
          sel.value = llm.provider;
          modelEl.value = llm.model || 'gemma3:4b';
          urlEl.value = llm.base_url || 'http://localhost:11434';
        } else {
          sel.value = 'ollama';
          modelEl.value = 'gemma3:4b';
          urlEl.value = 'http://localhost:11434';
        }
      }
      if (llm.provider === 'ollama') {
        banner.className = 'banner success';
        banner.innerHTML = `<strong>Local Ollama Mode Active:</strong> model <code>${escapeHtml(llm.model)}</code> at <code>${escapeHtml(llm.base_url)}</code> (no API key required).`;
      } else if (llm.configured) {
        banner.className = 'banner success';
        banner.innerHTML = `<strong>Hosted LLM Ready:</strong> provider <code>${escapeHtml(llm.provider)}</code>, model <code>${escapeHtml(llm.model)}</code>.`;
      } else {
        banner.className = 'banner warn';
        banner.innerHTML = `<strong>Hosted LLM (${escapeHtml(llm.provider)}):</strong> <code>LLM_API_KEY</code> is not set in <code>.env</code> yet — or switch Provider above to <strong>ollama</strong> to run locally on your machine.`;
      }
    }
    async function applyLlmConfig() {
      const provider = document.getElementById('llm-provider-select').value;
      const model = document.getElementById('llm-model-input').value.trim();
      const base_url = document.getElementById('llm-url-input').value.trim();
      const banner = document.getElementById('llm-status-banner');
      try {
        const res = await fetch('/api/llm/config', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ provider, model, base_url })
        });
        const data = await res.json();
        if (!res.ok) {
          banner.className = 'banner error';
          banner.textContent = data.detail || 'Failed to update LLM configuration.';
        } else {
          document.getElementById('llm-model-input').dataset.edited = '1';
          renderLlmBanner(data.llm);
        }
      } catch (e) {
        banner.className = 'banner error';
        banner.textContent = 'Network error updating LLM configuration.';
      }
    }
    function renderRepoBanner(r, llm) {
      const banner = document.getElementById('repo-status-banner');
      if (r.status === 'ready') {
        banner.className = 'banner success';
        const llmNote = (llm && !llm.configured) ? ' | Note: LLM_API_KEY not configured yet in .env' : '';
        banner.innerHTML = `<strong>Repository Ready:</strong> <code>${r.repo_name}</code> (<code>${r.repo_path}</code>) — ` +
          `${r.files_indexed} files, ${r.entities_count} entities, ${r.chunks_count} chunks, ${r.edges_count} graph edges ` +
          `(ingested=${r.files_ingested}, unchanged_skipped=${r.files_skipped_unchanged}, ${r.indexing_duration_ms} ms)${llmNote}`;
      } else if (r.status === 'indexing') {
        banner.className = 'banner info';
        banner.textContent = `Indexing in progress for ${r.repo_path || ''}...`;
      } else if (r.status === 'error') {
        banner.className = 'banner error';
        banner.textContent = `Error: ${r.last_error || 'Failed to load repository.'}`;
      }
    }
    async function indexRepository() {
      const path = document.getElementById('repo-path-input').value.trim();
      const banner = document.getElementById('repo-status-banner');
      if (!path) {
        banner.className = 'banner error';
        banner.textContent = 'Please enter a local repository directory path.';
        return;
      }
      requestInFlight = true;
      updateButtons();
      banner.className = 'banner info';
      banner.textContent = `Indexing repository '${path}'...`;
      try {
        const res = await fetch('/api/repository/index', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ repo_path: path, incremental: true })
        });
        const data = await res.json();
        if (!res.ok) {
          banner.className = 'banner error';
          banner.textContent = data.detail || data.error || 'Failed to index repository.';
        } else {
          repoReady = Boolean(data.repository && data.repository.is_ready);
          renderRepoBanner(data.repository, null);
        }
      } catch (err) {
        banner.className = 'banner error';
        banner.textContent = 'Network error while indexing repository.';
      } finally {
        requestInFlight = false;
        updateButtons();
      }
    }
    function escapeHtml(s) {
      const div = document.createElement('div');
      div.textContent = s || '';
      return div.innerHTML;
    }
    async function submitQuestion(retrieveOnly = false) {
      const q = document.getElementById('question-input').value.trim();
      const statusEl = document.getElementById('answer-status');
      const ansEl = document.getElementById('answer-container');
      if (!q) {
        statusEl.innerHTML = '<div class="banner error">Please enter a question before submitting.</div>';
        return;
      }
      requestInFlight = true;
      updateButtons();
      statusEl.innerHTML = '<div class="banner info">Step 1/2: Running hybrid retrieval (Graph + BM25F + Vector)...</div>';
      let timerId = null;
      try {
        // Step 1: Instant retrieval (<50ms) so source code chunks appear immediately in Section 3
        const retRes = await fetch('/api/retrieve', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q })
        });
        const retData = await retRes.json();
        if (retRes.ok && retData.sources) {
          renderSources(retData);
        }
        if (retrieveOnly) {
          statusEl.innerHTML = `<div class="banner success">Retrieved ${(retData.sources || []).length} source chunk(s) in ${retData.metrics ? retData.metrics.total_ms.toFixed(1) : "<50"} ms (LLM generation skipped).</div>`;
          ansEl.innerHTML = '<p class="meta-line">Showing retrieved source-code evidence below. Click <strong>Submit Question (Retrieve + LLM Answer)</strong> to generate a natural-language explanation.</p>';
          return;
        }
        // Step 2: Sync UI LLM bar settings & generate grounded LLM answer with a live elapsed timer
        let elapsedSec = 0;
        const prov = document.getElementById('llm-provider-select').value;
        const model = document.getElementById('llm-model-input').value.trim() || (prov === 'ollama' ? 'gemma3:4b' : '');
        const baseUrl = document.getElementById('llm-url-input').value.trim();
        await fetch('/api/llm/config', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ provider: prov, model: model, base_url: baseUrl })
        });
        const updateTimerBanner = () => {
          statusEl.innerHTML = `<div class="banner info"><strong>Step 2/2:</strong> Retrieved ${(retData.sources || []).length} code chunk(s) (shown below). Generating grounded explanation via <code>${escapeHtml(prov)}/${escapeHtml(model)}</code>... <strong>(${elapsedSec}s elapsed)</strong><br><span style="font-size:0.82rem;">Note: First run with a local Ollama model may take 15–60s while Ollama loads model weights into RAM/VRAM.</span></div>`;
        };
        updateTimerBanner();
        timerId = setInterval(() => { elapsedSec += 1; updateTimerBanner(); }, 1000);

        const res = await fetch('/api/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q })
        });
        const data = await res.json();
        if (!res.ok || !data.ok) {
          const errMsg = data.detail || data.error || 'Failed to generate answer.';
          statusEl.innerHTML = `<div class="banner error"><strong>LLM Generation Error:</strong> ${escapeHtml(errMsg)}<br><span style="font-size:0.84rem;">Tip: The retrieved source-code evidence is still displayed below! If using Ollama, verify <code>ollama serve</code> is running and the model is pulled (<code>ollama list</code>).</span></div>`;
          if (data.sources && data.sources.length > 0) {
            renderSources(data);
          }
        } else {
          statusEl.innerHTML = `<div class="banner success">Answer generated via <code>${escapeHtml(data.llm_provider || prov)}/${escapeHtml(data.llm_model || model)}</code>.</div>`;
          ansEl.innerHTML =
            `<h3>Generated Explanation</h3><div class="answer-box">${escapeHtml(data.answer)}</div>`;
          renderSources(data);
        }
      } catch (err) {
        statusEl.innerHTML = '<div class="banner error">Network error while communicating with backend.</div>';
      } finally {
        if (timerId) clearInterval(timerId);
        requestInFlight = false;
        updateButtons();
      }
    }
    function renderSources(data) {
      const container = document.getElementById('sources-container');
      const sources = data.sources || [];
      let htmlParts = [`<h3>Supporting Source Evidence (${sources.length} chunk${sources.length === 1 ? '' : 's'})</h3>`];
      if (sources.length === 0) {
        htmlParts.push('<p class="meta-line">No source-code chunks matched this query.</p>');
      } else {
        sources.forEach((src, i) => {
          const sym = src.qualified_name || src.symbol_name || '<module>';
          const title = `[${i + 1}] ${src.file_path} (${src.line_range}) — ${sym} [${src.origin}, score=${src.score}]`;
          const sig = src.signature ? `<div class="meta-line"><strong>Signature:</strong> <code>${escapeHtml(src.signature)}</code></div>` : '';
          const reasons = (src.retrieval_reasons || []).join('; ');
          htmlParts.push(
            `<details class="source-item">` +
            `<summary>${escapeHtml(title)}</summary>` +
            `<div class="meta-line"><strong>Chunk ID:</strong> <code>${escapeHtml(src.chunk_id)}</code> | <strong>Language:</strong> ${escapeHtml(src.language)} | <strong>Role:</strong> ${escapeHtml(src.chunk_type)}</div>` +
            sig +
            `<div class="meta-line"><strong>Provenance:</strong> ${escapeHtml(reasons)}</div>` +
            `<pre class="code-excerpt">${escapeHtml(src.excerpt)}</pre>` +
            `</details>`
          );
        });
      }
      container.innerHTML = htmlParts.join('');
    }
    refreshStatus();
  </script>
</body>
</html>
"""


try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse
    from pydantic import BaseModel
except ImportError:  # pragma: no cover
    FastAPI = None  # type: ignore
    HTTPException = Exception  # type: ignore
    HTMLResponse = Any  # type: ignore
    JSONResponse = Any  # type: ignore
    BaseModel = object  # type: ignore


class IndexRepoRequest(BaseModel):  # type: ignore[misc]
    repo_path: str
    source_roots: Optional[List[str]] = None
    split_classes_into_methods: bool = True
    incremental: bool = True


class QueryRequest(BaseModel):  # type: ignore[misc]
    question: str
    conversation_history: Optional[List[Dict[str, str]]] = None


class LLMConfigUpdateRequest(BaseModel):  # type: ignore[misc]
    provider: str = "ollama"
    model: Optional[str] = None
    base_url: Optional[str] = None


def create_app(backend: Optional[GraphRAGWebBackend] = None) -> Any:
    """Create and configure the FastAPI application wrapping `GraphRAGWebBackend`."""
    if FastAPI is None:
        raise RuntimeError("FastAPI is required to create the web application.")

    service = backend or GraphRAGWebBackend()
    fastapi_app = FastAPI(
        title="Multilingual GraphRAG Codebase Assistant API",
        version="0.7.0",
        description="Backend API for repository indexing, hybrid retrieval, and grounded LLM answer generation.",
    )
    fastapi_app.state.backend = service

    @fastapi_app.get("/", response_class=HTMLResponse)
    def index_page() -> HTMLResponse:
        return HTMLResponse(content=_BUILTIN_HTML_UI, status_code=200)

    @fastapi_app.get("/api/status")
    def get_status() -> Dict[str, Any]:
        return service.get_system_status()

    @fastapi_app.get("/api/repository/status")
    def get_repo_status() -> Dict[str, Any]:
        return service.get_repository_status().to_dict()

    @fastapi_app.post("/api/repository/index")
    def index_repository_endpoint(req: IndexRepoRequest) -> JSONResponse:
        try:
            status_view = service.load_or_sync_repository(
                req.repo_path,
                source_roots=req.source_roots,
                split_classes_into_methods=req.split_classes_into_methods,
                incremental=req.incremental,
            )
            return JSONResponse(
                status_code=200,
                content={"ok": True, "repository": status_view.to_dict()},
            )
        except DuplicateOperationError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except RepositoryValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=redact_secrets(str(exc))) from exc

    @fastapi_app.post("/api/retrieve")
    def retrieve_only_endpoint(req: QueryRequest) -> JSONResponse:
        try:
            view = service.retrieve_only(req.question)
            return JSONResponse(status_code=200, content=view.to_dict())
        except DuplicateOperationError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (RepositoryNotReadyError, QueryValidationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=redact_secrets(str(exc))) from exc

    @fastapi_app.post("/api/query")
    def query_endpoint(req: QueryRequest) -> JSONResponse:
        try:
            view = service.ask_question(
                req.question,
                conversation_history=req.conversation_history,
            )
            return JSONResponse(status_code=view.status_code, content=view.to_dict())
        except DuplicateOperationError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (RepositoryNotReadyError, QueryValidationError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=redact_secrets(str(exc))) from exc

    @fastapi_app.post("/api/llm/config")
    def configure_llm_endpoint(req: LLMConfigUpdateRequest) -> Dict[str, Any]:
        try:
            llm_info = service.configure_llm(
                provider=req.provider,
                model=req.model,
                base_url=req.base_url,
            )
            return {"ok": True, "llm": llm_info}
        except LLMConfigurationError as exc:
            raise HTTPException(status_code=400, detail=redact_secrets(str(exc))) from exc

    @fastapi_app.get("/api/ollama/models")
    def get_ollama_models_endpoint(base_url: str = "http://localhost:11434") -> Dict[str, Any]:
        models = list_ollama_models(base_url=base_url)
        return {"ok": True, "base_url": base_url, "models": models}

    @fastapi_app.post("/api/conversation/clear")
    def clear_conversation_endpoint() -> Dict[str, Any]:
        service.clear_conversation()
        return {"ok": True, "conversation_turns": 0}

    return fastapi_app


try:
    app = create_app()
except Exception:  # pragma: no cover
    app = None
