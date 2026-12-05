"""Phase 6: Hybrid Retrieval Orchestrator (Graph + Keyword BM25F + Semantic Vector + RRF + Graph Expansion).

Combines the existing Neo4j property-graph retriever (`GraphRetriever` / `CodeRetriever`),
the field-aware BM25F lexical retriever (`KeywordRetriever`), and the semantic vector
retriever (`VectorRetriever`) into a modular, backward-compatible orchestration pipeline:

1. **Query Planning (`HybridQueryPlanner`, `HybridQueryPlan`)**:
   - Reuses `QueryUnderstandingService` and `QueryPlanner`.
   - Deterministically detects exact symbol anchors, file anchors, and structural intents
     without requiring an LLM call for clear symbol-anchored queries.
   - Optionally delegates ambiguous natural-language queries to the existing `LLMProvider`.
   - Produces a validated, structured `HybridQueryPlan` specifying which retrievers to run
     (`use_graph`, `use_keyword`, `use_vector`) and whether post-retrieval graph expansion
     (`perform_graph_expansion`) should be executed.
2. **Flexible Retrieval Orchestration (`HybridRetrievalOrchestrator`)**:
   - *Symbol-anchored structural queries*: Resolves symbol via graph (with lexical fallback),
     traverses requested relationships, fetches chunks, and skips keyword/vector unless the
     question also asks about behavior/explanation.
   - *Conceptual queries without symbol anchors*: Runs keyword and vector retrieval (in parallel
     when configured), fuses candidates via Reciprocal Rank Fusion (RRF), maps candidate chunks
     to graph entities, and performs bounded structural expansion.
   - *Architecture questions*: Starts with graph-level module and cross-file structure and
     selectively attaches supporting chunks.
   - *Ambiguous or broad queries*: Uses a conservative retrieval plan preferring high-confidence
     direct evidence over deep graph traversal.
3. **Candidate Fusion (`ReciprocalRankFusion`, `FusedChunkCandidate`)**:
   - Combines ranked lists using Reciprocal Rank Fusion:
       `RRF_score(d) = sum_{r in Retrievers} weight_r / (k + rank_r(d))`
     with default `k = 60` (Cormack et al., SIGIR 2009) so uncalibrated BM25 scores,
     cosine similarities, and graph hop ranks are never naively added together.
   - Deduplicates by canonical `chunk_id` while preserving per-retriever ranks, raw scores,
     and provenance (`graph`, `keyword`, `vector`, `graph_expansion`).
4. **Bounded Graph Expansion & Relationship Confidence (`RelationshipConfidence`, `ClassifiedGraphEdge`)**:
   - Expands from top candidate entities with strict caps on seed count, per-seed neighbors,
     total expanded nodes, and hop depth.
   - Preserves the distinction between `confirmed` relationships (unambiguously resolved
     internal edges) and `uncertain` relationships (`CALLS_EXTERNAL`, `INHERITS_EXTERNAL`,
     `IMPORTS_EXTERNAL`, or ambiguous multi-target polymorphic call names).
5. **Configurable Reranking & Context-Budget Selection (`Reranker`, `IntentAwareReranker`)**:
   - Applies an optional, bounded reranker over the top fused candidates.
   - Selects final evidence using relevance, intent alignment, file diversity, dependency
     coverage, duplicate content removal, and configurable character/token budgets.
6. **Context Construction (`HybridQueryContext`)**:
   - Extends `QueryContext` for 100% backward compatibility with `ContextBuilder` and
     `AnswerGenerator`, keeping source code separate from structural summaries and
     explicitly communicating weak/conflicting retrieval or uncertain relationships.
"""
from __future__ import annotations

import collections
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
import enum
import hashlib
import logging
import re
import time
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Protocol,
    Sequence,
    Set,
    Tuple,
    Union,
)

from .code_retriever import CodeRetrievalResult, CodeRetriever, RetrievedCodeSnippet
from .context_builder import (
    AnswerGenerator,
    ContextBuilder,
    ContextConfig,
    QueryContext,
    RetrievalMetrics,
)
from .graph_retriever import (
    GraphEdgeHit,
    GraphEntityHit,
    GraphModuleHit,
    GraphPathHit,
    GraphRetrievalResult,
    GraphRetriever,
)
from .keyword_retriever import (
    ALL_LEXICAL_STOPWORDS,
    KeywordRetrievalResult,
    KeywordRetriever,
    KeywordSearchHit,
    split_identifier_subtokens,
    stem_token,
    tokenize_code_text,
)
from .models import Chunk, Entity, ModuleInfo, RepositoryIndex
from .neo4j_ingestor import GraphNode, InMemoryGraphDB
from .query_planner import PlannedQuery, QueryPlanner, RetrievalPlan
from .query_understanding import (
    AllowedRelationshipType,
    DEFAULT_RESULT_LIMIT,
    DEFAULT_TRAVERSAL_DEPTH,
    LLMProvider,
    MAX_RESULT_LIMIT,
    MAX_TRAVERSAL_DEPTH,
    QUERY_SPEC_JSON_SCHEMA,
    QueryIntent,
    QuerySpec,
    QueryUnderstandingService,
    QueryValidationError,
    TraversalDirection,
    validate_query_spec,
)
from .vector_retriever import (
    VectorRetrievalResult,
    VectorRetriever,
    VectorSearchHit,
)

logger = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# 1. QUERY PLANNING & INTENT ROUTING MODELS
# ════════════════════════════════════════════════════════════════════════════

class SubIntent(str, enum.Enum):
    """Fine-grained query sub-intents for hybrid orchestration routing."""

    EXACT_SYMBOL_LOOKUP = "exact_symbol_lookup"
    CALL_HIERARCHY = "call_hierarchy"
    DEPENDENCY_TRACING = "dependency_tracing"
    IMPORTS_AND_INHERITANCE = "imports_and_inheritance"
    EXPLAIN_FUNCTION = "explain_function"
    BEHAVIOR_IMPLEMENTATION = "behavior_implementation"
    FILE_SUMMARY = "file_summary"
    BROAD_ARCHITECTURE = "broad_architecture"
    AMBIGUOUS_BROAD = "ambiguous_broad"
    GENERAL_UNDERSTANDING = "general_understanding"


class RelationshipConfidence(str, enum.Enum):
    """Confidence level of a graph relationship."""

    CONFIRMED = "confirmed"    # Unambiguously resolved internal static relationship
    UNCERTAIN = "uncertain"    # External symbol, unresolved target, or ambiguous multi-target call


@dataclass(frozen=True)
class HybridQueryPlan:
    """Validated, structured execution plan produced by `HybridQueryPlanner`."""

    question: str
    spec: QuerySpec
    sub_intent: SubIntent
    has_symbol_anchor: bool
    has_file_anchor: bool
    asks_about_behavior: bool
    is_ambiguous_or_broad: bool
    use_graph_retrieval: bool
    use_keyword_retrieval: bool
    use_vector_retrieval: bool
    perform_graph_expansion: bool
    conservative_mode: bool = False
    used_llm_classifier: bool = False
    graph_plan: Optional[RetrievalPlan] = None
    expansion_relations: Tuple[str, ...] = ("CALLS", "INHERITS")
    expansion_direction: TraversalDirection = TraversalDirection.BOTH
    max_expansion_depth: int = 1
    routing_rationale: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.spec, QuerySpec):
            raise QueryValidationError("HybridQueryPlan.spec must be a validated QuerySpec")
        if not isinstance(self.sub_intent, SubIntent):
            raise QueryValidationError(f"Invalid sub_intent: {self.sub_intent!r}")
        if not (self.use_graph_retrieval or self.use_keyword_retrieval or self.use_vector_retrieval):
            raise QueryValidationError("HybridQueryPlan must enable at least one retrieval source")
        if self.max_expansion_depth < 0 or self.max_expansion_depth > MAX_TRAVERSAL_DEPTH:
            raise QueryValidationError(f"max_expansion_depth must be within 0..{MAX_TRAVERSAL_DEPTH}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "spec": self.spec.to_dict(),
            "sub_intent": self.sub_intent.value,
            "has_symbol_anchor": self.has_symbol_anchor,
            "has_file_anchor": self.has_file_anchor,
            "asks_about_behavior": self.asks_about_behavior,
            "is_ambiguous_or_broad": self.is_ambiguous_or_broad,
            "use_graph_retrieval": self.use_graph_retrieval,
            "use_keyword_retrieval": self.use_keyword_retrieval,
            "use_vector_retrieval": self.use_vector_retrieval,
            "perform_graph_expansion": self.perform_graph_expansion,
            "conservative_mode": self.conservative_mode,
            "used_llm_classifier": self.used_llm_classifier,
            "graph_plan": self.graph_plan.to_dict() if self.graph_plan else None,
            "expansion_relations": list(self.expansion_relations),
            "expansion_direction": self.expansion_direction.value,
            "max_expansion_depth": self.max_expansion_depth,
            "routing_rationale": list(self.routing_rationale),
        }


_BEHAVIOR_PATTERNS = re.compile(
    r"\b(?:how\s+does|how\s+is|how\s+do|why\s+does|why\s+is|explain|describe|"
    r"what\s+happens\s+when|walk\s+through|step\s+by\s+step|logic|algorithm|"
    r"behavior|behaviour|mechanism|implemented|implementation|handle|handles|"
    r"handling|process|processes|processing|validate|validates|retry|retries|"
    r"backoff|cache|caching|evict|eviction|flush|persisted|authenticate|"
    r"comment\s+fonctionne|cómo\s+funciona|كيف)\b",
    re.IGNORECASE,
)

_STRUCTURAL_ONLY_PATTERNS = re.compile(
    r"\b(?:who\s+calls|what\s+calls|which\s+functions\s+call|which\s+methods\s+call|"
    r"callers\s+of|called\s+by|invoked\s+by|callees\s+of|what\s+functions\s+does\s+\S+\s+call|"
    r"which\s+functions\s+does\s+\S+\s+call|subclasses\s+of|base\s+classes\s+of|"
    r"inherits\s+from|who\s+inherits|what\s+imports|who\s+imports|imported\s+by)\b",
    re.IGNORECASE,
)

_BROAD_AMBIGUOUS_PATTERNS = re.compile(
    r"^(?:help|explain\s+this|what\s+is\s+this|tell\s+me\s+about\s+the\s+code|"
    r"how\s+does\s+everything\s+work|what\s+does\s+this\s+repo\s+do|"
    r"show\s+me\s+the\s+code|overview|stuff|things)\W*$",
    re.IGNORECASE,
)


class HybridQueryPlanner:
    """Reuses and extends `QueryUnderstandingService` and `QueryPlanner` for hybrid routing.

    Key design rules:
    - Uses deterministic symbol/file/intent routing first.
    - Never makes a mandatory LLM call for simple exact-symbol or structural queries.
    - Invokes `llm_provider` ONLY when `use_llm_for_ambiguous=True`, an `llm_provider` is
      configured, and deterministic analysis finds no symbol/file anchor or clear structural intent.
    """

    def __init__(
        self,
        understanding_service: Optional[QueryUnderstandingService] = None,
        graph_planner: Optional[QueryPlanner] = None,
        llm_provider: Optional[LLMProvider] = None,
        known_symbols: Optional[Sequence[str]] = None,
        known_files: Optional[Sequence[str]] = None,
        use_llm_for_ambiguous: bool = True,
    ) -> None:
        self.llm_provider = llm_provider or (
            understanding_service.llm_provider if understanding_service else None
        )
        self.use_llm_for_ambiguous = use_llm_for_ambiguous
        # Deterministic understanding instance (llm_provider=None) for fast first-pass checks
        self._deterministic_understanding = QueryUnderstandingService(
            llm_provider=None,
            known_symbols=known_symbols
            or (list(understanding_service.known_symbols) if understanding_service else ()),
            known_files=known_files
            or (list(understanding_service.known_files) if understanding_service else ()),
        )
        self.understanding = understanding_service or self._deterministic_understanding
        self.graph_planner = graph_planner or QueryPlanner()

    def update_catalog(self, symbols: Iterable[str], files: Iterable[str]) -> None:
        self._deterministic_understanding.update_catalog(symbols, files)
        if self.understanding is not self._deterministic_understanding:
            self.understanding.update_catalog(symbols, files)

    def _is_known_symbol(self, candidate: Optional[str]) -> bool:
        if not candidate:
            return False
        known = self._deterministic_understanding.known_symbols
        if not known:
            return True
        if candidate in known:
            return True
        short = candidate.split(".")[-1]
        return short in known

    def _is_known_file(self, file_constraint: Optional[str]) -> bool:
        if not file_constraint:
            return False
        known_f = self._deterministic_understanding.known_files
        if not known_f:
            return True
        return any(f == file_constraint or f.endswith(file_constraint) for f in known_f)

    def plan(
        self,
        question: str,
        *,
        spec_override: Optional[QuerySpec] = None,
        graph_available: bool = True,
        keyword_available: bool = True,
        vector_available: bool = True,
    ) -> HybridQueryPlan:
        """Create a validated `HybridQueryPlan` for `question`."""
        if not isinstance(question, str) or not question.strip():
            raise QueryValidationError("Question must be a non-empty string")

        q_clean = question.strip()
        used_llm = False

        if spec_override is not None:
            spec = validate_query_spec(spec_override, original_question=q_clean)
        else:
            # Step 1: Deterministic analysis (zero LLM calls)
            det_spec = self._deterministic_understanding.understand(q_clean)
            has_det_anchor = bool(
                det_spec.target_symbol
                or det_spec.qualified_name
                or det_spec.file_constraint
                or det_spec.intent != QueryIntent.GENERAL_CODE_QUESTION
            )
            # Step 2: Only consult LLM classifier if query has no deterministic anchor/intent
            if (
                not has_det_anchor
                and self.use_llm_for_ambiguous
                and self.llm_provider is not None
            ):
                raw_llm = self.llm_provider.parse_question(q_clean, QUERY_SPEC_JSON_SCHEMA)
                spec = validate_query_spec(raw_llm, original_question=q_clean)
                used_llm = True
            else:
                spec = det_spec

        # Determine whether the symbol/file anchor is known or explicitly formatted in the query
        raw_sym = spec.qualified_name or spec.target_symbol
        explicit_backtick = f"`{raw_sym}`" in q_clean or (
            spec.target_symbol and f"`{spec.target_symbol}`" in q_clean
        )
        has_symbol_anchor = bool(
            raw_sym and (self._is_known_symbol(raw_sym) or explicit_backtick)
        )
        has_file_anchor = bool(
            spec.file_constraint and (self._is_known_file(spec.file_constraint) or "/" in spec.file_constraint or "." in spec.file_constraint)
        )

        # Check behavioral vs structural signals
        asks_behavior = bool(_BEHAVIOR_PATTERNS.search(q_clean))
        is_strictly_structural = bool(_STRUCTURAL_ONLY_PATTERNS.search(q_clean)) and not asks_behavior

        # Detect broad / vague / under-specified queries
        meaningful_terms = tokenize_code_text(q_clean, drop_stopwords=True, include_stems=False)
        is_ambiguous_or_broad = bool(
            spec.needs_clarification
            or _BROAD_AMBIGUOUS_PATTERNS.match(q_clean)
            or (
                not has_symbol_anchor
                and not has_file_anchor
                and spec.intent == QueryIntent.GENERAL_CODE_QUESTION
                and len(meaningful_terms) <= 1
            )
        )

        rationale: List[str] = []
        sub_intent = SubIntent.GENERAL_UNDERSTANDING
        use_graph = False
        use_keyword = False
        use_vector = False
        perform_expansion = False
        conservative_mode = False
        expansion_relations: Tuple[str, ...] = ("CALLS", "INHERITS")
        expansion_direction = TraversalDirection.BOTH
        max_expansion_depth = 1

        # ── Route A: Broad Architecture Questions ────────────────────────────
        if spec.intent == QueryIntent.ARCHITECTURE:
            sub_intent = SubIntent.BROAD_ARCHITECTURE
            use_graph = graph_available
            # Only supplement with keyword/vector if the architecture question also names specific domain concepts
            has_domain_concepts = len(meaningful_terms) >= 2
            use_keyword = keyword_available and (has_domain_concepts or not use_graph)
            use_vector = vector_available and (has_domain_concepts or not use_graph)
            perform_expansion = False
            expansion_relations = ("IMPORTS", "CALLS", "INHERITS")
            rationale.append("Architecture intent: start with module-level graph overview and cross-file dependency bridges.")

        # ── Route B: File Overview Questions ─────────────────────────────────
        elif spec.intent == QueryIntent.FILE_OVERVIEW and has_file_anchor:
            sub_intent = SubIntent.FILE_SUMMARY
            use_graph = graph_available
            use_keyword = keyword_available and (asks_behavior or not use_graph)
            use_vector = vector_available and (asks_behavior or not use_graph)
            perform_expansion = False
            rationale.append(f"File overview for '{spec.file_constraint}': retrieve module structure and defined symbols from graph.")

        # ── Route C: Symbol-Anchored Questions ───────────────────────────────
        elif has_symbol_anchor or (raw_sym and spec.intent in (
            QueryIntent.SYMBOL_LOOKUP,
            QueryIntent.CALLERS,
            QueryIntent.CALLEES,
            QueryIntent.DEPENDENCY_TRACE,
            QueryIntent.IMPORTS,
            QueryIntent.INHERITANCE,
        )):
            if spec.intent in (QueryIntent.CALLERS, QueryIntent.CALLEES):
                sub_intent = SubIntent.CALL_HIERARCHY
                use_graph = graph_available
                use_keyword = keyword_available and (asks_behavior or not use_graph)
                use_vector = vector_available and (asks_behavior and len(meaningful_terms) >= 3)
                perform_expansion = False  # Primary graph plan already traverses callers/callees
                expansion_relations = ("CALLS",)
                expansion_direction = spec.direction
                rationale.append(
                    f"Symbol-anchored call hierarchy ({spec.intent.value} of '{raw_sym}'): "
                    "execute parameterized Cypher traversal."
                )
            elif spec.intent == QueryIntent.DEPENDENCY_TRACE:
                sub_intent = SubIntent.DEPENDENCY_TRACING
                use_graph = graph_available
                use_keyword = keyword_available and (asks_behavior or not use_graph)
                use_vector = vector_available and asks_behavior
                perform_expansion = False  # Handled by bounded multi-hop graph plan
                expansion_relations = ("CALLS", "INHERITS")
                expansion_direction = spec.direction
                max_expansion_depth = min(spec.max_depth, 3)
                rationale.append(f"Dependency trace on '{raw_sym}' up to {spec.max_depth} hops via graph retriever.")
            elif spec.intent in (QueryIntent.IMPORTS, QueryIntent.INHERITANCE):
                sub_intent = SubIntent.IMPORTS_AND_INHERITANCE
                use_graph = graph_available
                use_keyword = keyword_available and not use_graph
                use_vector = False
                perform_expansion = False
                expansion_relations = ("INHERITS",) if spec.intent == QueryIntent.INHERITANCE else ("IMPORTS",)
                expansion_direction = spec.direction
                rationale.append(f"Structural {spec.intent.value} query on '{raw_sym}': graph traversal only.")
            elif asks_behavior and not is_strictly_structural:
                sub_intent = SubIntent.EXPLAIN_FUNCTION
                use_graph = graph_available
                use_keyword = keyword_available
                use_vector = vector_available
                perform_expansion = graph_available
                expansion_relations = ("CALLS", "INHERITS")
                expansion_direction = TraversalDirection.OUTGOING
                max_expansion_depth = 1
                rationale.append(
                    f"Function/symbol explanation for '{raw_sym}': resolve symbol in graph, expand direct callees, "
                    "and supplement with keyword + vector retrieval for behavioral context."
                )
            else:
                sub_intent = SubIntent.EXACT_SYMBOL_LOOKUP
                use_graph = graph_available
                # Do NOT run vector retrieval for a simple exact symbol lookup when graph is available
                use_keyword = keyword_available and not use_graph
                use_vector = False
                perform_expansion = False
                rationale.append(f"Exact symbol lookup for '{raw_sym}': deterministic graph resolution without LLM or vector overhead.")

        # ── Route D: Ambiguous or Broad Under-Specified Queries ──────────────
        elif is_ambiguous_or_broad:
            sub_intent = SubIntent.AMBIGUOUS_BROAD
            conservative_mode = True
            use_keyword = keyword_available
            use_vector = vector_available
            use_graph = graph_available and not (use_keyword or use_vector)
            perform_expansion = False
            max_expansion_depth = 0
            rationale.append(
                "Ambiguous or broad query detected: using conservative retrieval plan (high-confidence direct "
                "lexical/semantic hits only, uncontrolled graph expansion disabled)."
            )

        # ── Route E: Conceptual / Behavior Queries Without Symbol Anchors ────
        else:
            sub_intent = SubIntent.BEHAVIOR_IMPLEMENTATION if asks_behavior else SubIntent.GENERAL_UNDERSTANDING
            use_keyword = keyword_available
            use_vector = vector_available
            # Do not run full-repo unanchored graph overview when keyword/vector can pinpoint candidate chunks first;
            # instead, use post-retrieval graph expansion from the top fused chunk entities!
            use_graph = graph_available and not (use_keyword or use_vector)
            perform_expansion = graph_available and (use_keyword or use_vector)
            expansion_relations = ("CALLS", "INHERITS")
            expansion_direction = TraversalDirection.BOTH
            max_expansion_depth = 1
            rationale.append(
                "Conceptual query without known symbol anchor: running keyword (BM25F) + semantic vector retrieval, "
                "fusing via RRF, and expanding top candidate entities in the code graph."
            )

        # Ensure at least one available retriever is active
        if not (use_graph or use_keyword or use_vector):
            use_graph = graph_available
            use_keyword = keyword_available or not use_graph
            use_vector = vector_available

        graph_plan: Optional[RetrievalPlan] = None
        if use_graph:
            # Build underlying Neo4j RetrievalPlan using existing QueryPlanner
            # If spec was marked conceptual-only because target_symbol was unknown to heuristics,
            # but we only want graph overview when use_graph=True, QueryPlanner handles it.
            graph_plan = self.graph_planner.plan(spec)

        return HybridQueryPlan(
            question=q_clean,
            spec=spec,
            sub_intent=sub_intent,
            has_symbol_anchor=has_symbol_anchor,
            has_file_anchor=has_file_anchor,
            asks_about_behavior=asks_behavior,
            is_ambiguous_or_broad=is_ambiguous_or_broad,
            use_graph_retrieval=use_graph,
            use_keyword_retrieval=use_keyword,
            use_vector_retrieval=use_vector,
            perform_graph_expansion=perform_expansion,
            conservative_mode=conservative_mode,
            used_llm_classifier=used_llm,
            graph_plan=graph_plan,
            expansion_relations=expansion_relations,
            expansion_direction=expansion_direction,
            max_expansion_depth=max_expansion_depth,
            routing_rationale=tuple(rationale),
        )


# ════════════════════════════════════════════════════════════════════════════
# 2. CANDIDATE FUSION (RECIPROCAL RANK FUSION - RRF)
# ════════════════════════════════════════════════════════════════════════════

# Default RRF constant k = 60, introduced by Cormack, Clarke & Buettcher (SIGIR 2009),
# "Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods".
# Choice rationale:
# - Raw BM25F scores (unbounded [0, +inf)), cosine similarities ([-1, 1]), and graph hop
#   scores are on incompatible scales and must NEVER be naively summed.
# - Setting k = 60 smooths the reciprocal rank curve 1 / (k + rank) so a single outlier #1
#   rank from one noisy retriever (1/61 = 0.01639) does not overwhelm a candidate consistently
#   ranked near the top across multiple independent retrievers (e.g., rank #2 in two retrievers
#   yields 2/62 = 0.03226 > 0.01639).
DEFAULT_RRF_K: int = 60


@dataclass(frozen=True)
class FusionConfig:
    """Configuration for Reciprocal Rank Fusion (RRF)."""

    rrf_k: int = DEFAULT_RRF_K
    graph_weight: float = 1.0
    keyword_weight: float = 1.0
    vector_weight: float = 1.0
    graph_expansion_weight: float = 0.75
    min_keyword_score_for_confidence: float = 4.0
    min_vector_cosine_for_confidence: float = 0.18

    def __post_init__(self) -> None:
        if self.rrf_k < 1:
            raise ValueError("rrf_k must be >= 1")


@dataclass
class FusedChunkCandidate:
    """One canonical code chunk deduplicated across graph, keyword, vector, and expansion sources."""

    chunk_id: str
    file_path: str
    language: str
    chunk_type: str
    strategy: str
    start_line: int
    end_line: int
    text: str
    context_header: str
    qualified_name: Optional[str] = None
    symbol_name: Optional[str] = None
    signature: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    parses_standalone: bool = True
    entity_ids: List[str] = field(default_factory=list)
    retrieval_sources: List[str] = field(default_factory=list)   # ["graph", "keyword", "vector", "graph_expansion"]
    ranks_by_source: Dict[str, int] = field(default_factory=dict)  # 1-based rank in each contributing retriever
    raw_scores_by_source: Dict[str, float] = field(default_factory=dict)
    retrieval_reasons: List[str] = field(default_factory=list)
    min_hop_distance: int = 0
    is_seed_chunk: bool = False
    is_primary_chunk: bool = False
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
    final_score: float = 0.0
    is_low_confidence: bool = False

    @property
    def origin_label(self) -> str:
        """Human-readable origin tag (`graph`, `keyword`, `vector`, or `multiple_sources(...)`)."""
        if not self.retrieval_sources:
            return "unknown"
        if len(self.retrieval_sources) == 1:
            return self.retrieval_sources[0]
        return f"multiple({'+'.join(self.retrieval_sources)})"

    def to_code_snippet(self) -> RetrievedCodeSnippet:
        """Convert to a `RetrievedCodeSnippet` preserving full provenance in `retrieval_reasons`."""
        rank_details = ", ".join(
            f"{src}#rank={ self.ranks_by_source[src] }(raw={self.raw_scores_by_source.get(src, 0.0):.3f})"
            for src in self.retrieval_sources
            if src in self.ranks_by_source
        )
        header_reason = f"[Origin: {self.origin_label} | RRF={self.rrf_score:.5f}" + (
            f" | {rank_details}]" if rank_details else "]"
        )
        all_reasons = [header_reason] + [r for r in self.retrieval_reasons if r != header_reason]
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
            entity_ids=list(self.entity_ids),
            retrieval_reasons=all_reasons,
            min_hop_distance=self.min_hop_distance,
            is_seed_chunk=self.is_seed_chunk,
            is_primary_chunk=self.is_primary_chunk,
            relevance_score=round(self.final_score, 4),
        )

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["origin_label"] = self.origin_label
        d["rrf_score"] = round(self.rrf_score, 6)
        d["final_score"] = round(self.final_score, 6)
        if self.rerank_score is not None:
            d["rerank_score"] = round(self.rerank_score, 6)
        return d


class ReciprocalRankFusion:
    """Rank-based candidate fusion across graph, keyword, vector, and graph-expansion retrievers.

    Calculates:
        `RRF_score(d) = sum_{r in Retrievers} weight_r * (1.0 / (k + rank_r(d)))`
    where `rank_r(d)` is the 1-based rank of chunk `d` in retriever `r`.
    Never sums uncalibrated raw scores across retrievers.
    """

    def __init__(self, config: Optional[FusionConfig] = None) -> None:
        self.config = config or FusionConfig()

    def fuse(
        self,
        *,
        graph_snippets: Sequence[RetrievedCodeSnippet] = (),
        keyword_hits: Sequence[KeywordSearchHit] = (),
        vector_hits: Sequence[VectorSearchHit] = (),
        expansion_snippets: Sequence[RetrievedCodeSnippet] = (),
    ) -> List[FusedChunkCandidate]:
        cfg = self.config
        k = float(cfg.rrf_k)
        by_id: Dict[str, FusedChunkCandidate] = {}

        def _ensure_candidate(
            *,
            chunk_id: str,
            file_path: str,
            language: str,
            chunk_type: str,
            strategy: str,
            start_line: int,
            end_line: int,
            text: str,
            context_header: str,
            qualified_name: Optional[str],
            symbol_name: Optional[str],
            signature: Optional[str],
            parent_chunk_id: Optional[str],
            parses_standalone: bool,
            entity_ids: Sequence[str],
            min_hop_distance: int,
            is_seed_chunk: bool,
            is_primary_chunk: bool,
        ) -> FusedChunkCandidate:
            cand = by_id.get(chunk_id)
            if cand is None:
                cand = FusedChunkCandidate(
                    chunk_id=chunk_id,
                    file_path=file_path,
                    language=language,
                    chunk_type=chunk_type,
                    strategy=strategy,
                    start_line=start_line,
                    end_line=end_line,
                    text=text,
                    context_header=context_header,
                    qualified_name=qualified_name,
                    symbol_name=symbol_name or (qualified_name.split(".")[-1] if qualified_name else None),
                    signature=signature,
                    parent_chunk_id=parent_chunk_id,
                    parses_standalone=parses_standalone,
                    entity_ids=list(entity_ids),
                    min_hop_distance=min_hop_distance,
                    is_seed_chunk=is_seed_chunk,
                    is_primary_chunk=is_primary_chunk,
                )
                by_id[chunk_id] = cand
            else:
                for eid in entity_ids:
                    if eid and eid not in cand.entity_ids:
                        cand.entity_ids.append(eid)
                cand.min_hop_distance = min(cand.min_hop_distance, min_hop_distance)
                cand.is_seed_chunk = cand.is_seed_chunk or is_seed_chunk
                cand.is_primary_chunk = cand.is_primary_chunk or is_primary_chunk
                if not cand.signature and signature:
                    cand.signature = signature
                if not cand.qualified_name and qualified_name:
                    cand.qualified_name = qualified_name
            return cand

        # 1. Graph Retriever Candidates (ordered deterministically by hop distance, seed role, primary status)
        ordered_graph = sorted(
            graph_snippets,
            key=lambda s: (
                0 if s.is_seed_chunk else 1,
                s.min_hop_distance,
                0 if s.is_primary_chunk else 1,
                0 if s.strategy == "complete_entity" else 1,
                s.file_path,
                s.start_line,
            ),
        )
        seen_graph_ids: Set[str] = set()
        graph_rank = 0
        for gs in ordered_graph:
            if not gs.chunk_id or not gs.text or gs.chunk_id in seen_graph_ids:
                continue
            seen_graph_ids.add(gs.chunk_id)
            graph_rank += 1
            cand = _ensure_candidate(
                chunk_id=gs.chunk_id,
                file_path=gs.file_path,
                language=gs.language,
                chunk_type=gs.chunk_type,
                strategy=gs.strategy,
                start_line=gs.start_line,
                end_line=gs.end_line,
                text=gs.text,
                context_header=gs.context_header,
                qualified_name=gs.qualified_name,
                symbol_name=gs.qualified_name.split(".")[-1] if gs.qualified_name else None,
                signature=gs.signature,
                parent_chunk_id=gs.parent_chunk_id,
                parses_standalone=gs.parses_standalone,
                entity_ids=gs.entity_ids,
                min_hop_distance=gs.min_hop_distance,
                is_seed_chunk=gs.is_seed_chunk,
                is_primary_chunk=gs.is_primary_chunk,
            )
            if "graph" not in cand.retrieval_sources:
                cand.retrieval_sources.append("graph")
            cand.ranks_by_source["graph"] = graph_rank
            # Record structural hop score as raw diagnostic metadata only (never added to RRF directly)
            cand.raw_scores_by_source["graph"] = float(max(1.0, 100.0 - 15.0 * gs.min_hop_distance))
            cand.rrf_score += cfg.graph_weight * (1.0 / (k + graph_rank))
            for r in gs.retrieval_reasons:
                if r and r not in cand.retrieval_reasons:
                    cand.retrieval_reasons.append(r)

        # 2. Keyword (BM25F) Retriever Candidates
        seen_kw_ids: Set[str] = set()
        kw_rank = 0
        for kh in keyword_hits:
            if not kh.chunk_id or not kh.text or kh.chunk_id in seen_kw_ids:
                continue
            seen_kw_ids.add(kh.chunk_id)
            kw_rank += 1
            cand = _ensure_candidate(
                chunk_id=kh.chunk_id,
                file_path=kh.file_path,
                language=kh.language,
                chunk_type=kh.chunk_type,
                strategy=kh.strategy,
                start_line=kh.start_line,
                end_line=kh.end_line,
                text=kh.text,
                context_header=kh.context_header,
                qualified_name=kh.qualified_name,
                symbol_name=kh.symbol_name,
                signature=kh.signature,
                parent_chunk_id=kh.parent_chunk_id,
                parses_standalone=kh.parses_standalone,
                entity_ids=[kh.entity_id] if kh.entity_id else [],
                min_hop_distance=0,
                is_seed_chunk=True,
                is_primary_chunk=(kh.chunk_type in ("function", "method", "class", "header")),
            )
            if "keyword" not in cand.retrieval_sources:
                cand.retrieval_sources.append("keyword")
            cand.ranks_by_source["keyword"] = kw_rank
            cand.raw_scores_by_source["keyword"] = float(kh.score)
            cand.rrf_score += cfg.keyword_weight * (1.0 / (k + kw_rank))
            reason = f"Keyword BM25F rank #{kw_rank} ({kh.explanation})" if kh.explanation else f"Keyword BM25F rank #{kw_rank}"
            if reason not in cand.retrieval_reasons:
                cand.retrieval_reasons.append(reason)

        # 3. Vector (Semantic Cosine) Retriever Candidates
        seen_vec_ids: Set[str] = set()
        vec_rank = 0
        for vh in vector_hits:
            if not vh.chunk_id or not vh.text or vh.chunk_id in seen_vec_ids:
                continue
            seen_vec_ids.add(vh.chunk_id)
            vec_rank += 1
            cand = _ensure_candidate(
                chunk_id=vh.chunk_id,
                file_path=vh.file_path,
                language=vh.language,
                chunk_type=vh.chunk_type,
                strategy=vh.strategy,
                start_line=vh.start_line,
                end_line=vh.end_line,
                text=vh.text,
                context_header=vh.context_header,
                qualified_name=vh.qualified_name,
                symbol_name=vh.symbol_name,
                signature=vh.signature,
                parent_chunk_id=vh.parent_chunk_id,
                parses_standalone=vh.parses_standalone,
                entity_ids=[vh.entity_id] if vh.entity_id else [],
                min_hop_distance=0,
                is_seed_chunk=True,
                is_primary_chunk=(vh.chunk_type in ("function", "method", "class", "header")),
            )
            if "vector" not in cand.retrieval_sources:
                cand.retrieval_sources.append("vector")
            cand.ranks_by_source["vector"] = vec_rank
            cand.raw_scores_by_source["vector"] = float(vh.similarity_score)
            cand.rrf_score += cfg.vector_weight * (1.0 / (k + vec_rank))
            reason = f"Semantic vector rank #{vec_rank} (cosine={vh.similarity_score:.4f})"
            if reason not in cand.retrieval_reasons:
                cand.retrieval_reasons.append(reason)

        # 4. Post-Retrieval Graph Expansion Candidates
        seen_exp_ids: Set[str] = set()
        exp_rank = 0
        for es in expansion_snippets:
            if not es.chunk_id or not es.text or es.chunk_id in seen_exp_ids:
                continue
            seen_exp_ids.add(es.chunk_id)
            exp_rank += 1
            cand = _ensure_candidate(
                chunk_id=es.chunk_id,
                file_path=es.file_path,
                language=es.language,
                chunk_type=es.chunk_type,
                strategy=es.strategy,
                start_line=es.start_line,
                end_line=es.end_line,
                text=es.text,
                context_header=es.context_header,
                qualified_name=es.qualified_name,
                symbol_name=es.qualified_name.split(".")[-1] if es.qualified_name else None,
                signature=es.signature,
                parent_chunk_id=es.parent_chunk_id,
                parses_standalone=es.parses_standalone,
                entity_ids=es.entity_ids,
                min_hop_distance=max(1, es.min_hop_distance),
                is_seed_chunk=False,
                is_primary_chunk=es.is_primary_chunk,
            )
            if "graph_expansion" not in cand.retrieval_sources:
                cand.retrieval_sources.append("graph_expansion")
            cand.ranks_by_source["graph_expansion"] = exp_rank
            cand.raw_scores_by_source["graph_expansion"] = float(max(1.0, 80.0 - 15.0 * es.min_hop_distance))
            cand.rrf_score += cfg.graph_expansion_weight * (1.0 / (k + exp_rank))
            for r in es.retrieval_reasons:
                if r and r not in cand.retrieval_reasons:
                    cand.retrieval_reasons.append(r)

        # Evaluate per-candidate confidence (multiple sources are evidence, NOT automatic proof)
        fused_list: List[FusedChunkCandidate] = []
        for cand in by_id.values():
            kw_raw = cand.raw_scores_by_source.get("keyword")
            vec_raw = cand.raw_scores_by_source.get("vector")
            has_graph_direct = "graph" in cand.retrieval_sources

            low_kw = (kw_raw is not None) and (kw_raw < cfg.min_keyword_score_for_confidence)
            low_vec = (vec_raw is not None) and (vec_raw < cfg.min_vector_cosine_for_confidence)

            if not has_graph_direct and (
                (low_kw and low_vec)
                or (low_kw and vec_raw is None)
                or (low_vec and kw_raw is None)
            ):
                cand.is_low_confidence = True

            cand.final_score = cand.rrf_score
            fused_list.append(cand)

        fused_list.sort(
            key=lambda c: (
                -round(c.final_score, 8),
                0 if not c.is_low_confidence else 1,
                c.min_hop_distance,
                0 if c.is_primary_chunk else 1,
                c.file_path,
                c.start_line,
            )
        )
        return fused_list


# ════════════════════════════════════════════════════════════════════════════
# 3. BOUNDED GRAPH EXPANSION & CONFIRMED VS UNCERTAIN RELATIONSHIPS
# ════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class GraphExpansionConfig:
    """Bounds for post-retrieval structural graph expansion."""

    max_seed_entities: int = 5
    max_neighbors_per_seed: int = 4
    max_total_expanded_nodes: int = 10
    max_expansion_depth: int = 1
    include_external_Edges: bool = True

    def __post_init__(self) -> None:
        if self.max_seed_entities < 1:
            raise ValueError("max_seed_entities must be >= 1")
        if self.max_neighbors_per_seed < 1:
            raise ValueError("max_neighbors_per_seed must be >= 1")
        if self.max_total_expanded_nodes < 1:
            raise ValueError("max_total_expanded_nodes must be >= 1")
        if self.max_expansion_depth < 0 or self.max_expansion_depth > MAX_TRAVERSAL_DEPTH:
            raise ValueError(f"max_expansion_depth must be in 0..{MAX_TRAVERSAL_DEPTH}")


@dataclass(frozen=True)
class ClassifiedGraphEdge:
    """A graph relationship annotated with explicit confidence (`confirmed` vs `uncertain`)."""

    edge: GraphEdgeHit
    confidence: RelationshipConfidence
    uncertainty_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = self.edge.to_dict()
        d["confidence"] = self.confidence.value
        d["uncertainty_reason"] = self.uncertainty_reason
        return d

    def format_readable(self) -> str:
        base = self.edge.format_readable()
        if self.confidence == RelationshipConfidence.UNCERTAIN:
            reason_note = f": {self.uncertainty_reason}" if self.uncertainty_reason else ""
            return f"[UNCERTAIN{reason_note}] {base}"
        return f"[CONFIRMED] {base}"


@dataclass
class GraphExpansionResult:
    """Result of expanding structural context from candidate chunks."""

    expanded_entities: List[GraphEntityHit] = field(default_factory=list)
    expanded_edges: List[GraphEdgeHit] = field(default_factory=list)
    classified_edges: List[ClassifiedGraphEdge] = field(default_factory=list)
    expansion_snippets: List[RetrievedCodeSnippet] = field(default_factory=list)
    nodes_explored: int = 0
    edges_explored: int = 0
    truncated_by_limit: bool = False


class GraphContextExpander:
    """Expands promising candidate chunks into bounded graph neighbors and classifies relationship certainty."""

    def __init__(
        self,
        memory_db: Optional[InMemoryGraphDB] = None,
        repository_index: Optional[RepositoryIndex] = None,
        code_retriever: Optional[CodeRetriever] = None,
        config: Optional[GraphExpansionConfig] = None,
    ) -> None:
        self.memory_db = memory_db
        self.repository_index = repository_index
        self.code_retriever = code_retriever
        self.config = config or GraphExpansionConfig()
        self._short_name_counts: Counter[str] = self._build_short_name_counts()

    def _build_short_name_counts(self) -> Counter[str]:
        counts: Counter[str] = collections.Counter()
        if self.memory_db is not None:
            for node in self.memory_db.nodes.values():
                if "Entity" in node.labels:
                    nm = node.properties.get("name")
                    if nm:
                        counts[nm] += 1
        elif self.repository_index is not None:
            for ent in self.repository_index.entities:
                counts[ent.name] += 1
        return counts

    def classify_edges(self, edges: Sequence[GraphEdgeHit]) -> List[ClassifiedGraphEdge]:
        """Classify each `GraphEdgeHit` as `CONFIRMED` or `UNCERTAIN`.

        An edge is marked `UNCERTAIN` when:
        1. `edge.is_external` is True or `rel_type` ends with `_EXTERNAL` (unresolved external library/symbol).
        2. The relationship is a `CALLS` edge whose raw call target in the graph was an unqualified or
           `self.`/`this.` method name shared by multiple distinct entities in the repository, so static
           name matching alone cannot guarantee the runtime polymorphic target.
        """
        classified: List[ClassifiedGraphEdge] = []
        for e in edges:
            if e.is_external or e.rel_type.endswith("_EXTERNAL") or e.target_id.startswith("ext::"):
                classified.append(
                    ClassifiedGraphEdge(
                        edge=e,
                        confidence=RelationshipConfidence.UNCERTAIN,
                        uncertainty_reason="unresolved or external symbol not defined in repository",
                    )
                )
                continue

            # Check if an internal CALLS edge relied on an ambiguous short name across files
            raw_target = None
            if self.memory_db is not None:
                for rel in self.memory_db._out_edges.get(e.source_id, []):
                    if rel.rel_type == e.rel_type and rel.target_id == e.target_id:
                        raw_target = rel.properties.get("raw_target")
                        break

            target_short = e.target_name.split(".")[-1]
            name_freq = self._short_name_counts.get(target_short, 1)
            caller_enclosing_cls = None
            callee_enclosing_cls = None
            if self.memory_db is not None:
                if e.source_id in self.memory_db.nodes:
                    caller_enclosing_cls = self.memory_db.nodes[e.source_id].properties.get("enclosing_class")
                if e.target_id in self.memory_db.nodes:
                    callee_enclosing_cls = self.memory_db.nodes[e.target_id].properties.get("enclosing_class")

            is_same_class_self_call = (
                raw_target is not None
                and raw_target.startswith(("self.", "this."))
                and caller_enclosing_cls is not None
                and caller_enclosing_cls == callee_enclosing_cls
            )
            is_explicitly_qualified_call = (
                raw_target is not None
                and "." in raw_target
                and not raw_target.startswith(("self.", "this."))
                and e.target_name.endswith(raw_target)
            )

            if (
                e.rel_type == "CALLS"
                and name_freq > 1
                and not is_same_class_self_call
                and not is_explicitly_qualified_call
            ):
                classified.append(
                    ClassifiedGraphEdge(
                        edge=e,
                        confidence=RelationshipConfidence.UNCERTAIN,
                        uncertainty_reason=(
                            f"heuristic static call resolution: '{raw_target}' matches {name_freq} "
                            f"definitions of '{target_short}' across the repository"
                        ),
                    )
                )
            else:
                classified.append(
                    ClassifiedGraphEdge(
                        edge=e,
                        confidence=RelationshipConfidence.CONFIRMED,
                        uncertainty_reason=None,
                    )
                )
        return classified

    def expand_from_candidates(
        self,
        candidates: Sequence[FusedChunkCandidate],
        plan: HybridQueryPlan,
        existing_entity_ids: Optional[Set[str]] = None,
    ) -> GraphExpansionResult:
        """Expand structural context from the linked `:Entity` nodes of top fused candidates."""
        res = GraphExpansionResult()
        if self.memory_db is None or not plan.perform_graph_expansion or plan.max_expansion_depth < 1:
            return res

        db = self.memory_db
        cfg = self.config
        max_depth = min(plan.max_expansion_depth, cfg.max_expansion_depth)
        if max_depth < 1:
            return res

        # 1. Identify up to `max_seed_entities` unique entity IDs from top candidates
        seed_entity_ids: List[str] = []
        for cand in candidates:
            for eid in cand.entity_ids:
                if eid in db.nodes and "Entity" in db.nodes[eid].labels and eid not in seed_entity_ids:
                    seed_entity_ids.append(eid)
                    if len(seed_entity_ids) >= cfg.max_seed_entities:
                        break
            if len(seed_entity_ids) >= cfg.max_seed_entities:
                break

        if not seed_entity_ids:
            return res

        already_seen_entities: Set[str] = set(existing_entity_ids or ()) | set(seed_entity_ids)
        allowed_rels: Set[str] = set(plan.expansion_relations)
        if cfg.include_external_Edges and "CALLS" in allowed_rels:
            allowed_rels.add("CALLS_EXTERNAL")

        # Determine traversal directions based on sub_intent and plan
        go_outgoing = plan.expansion_direction in (TraversalDirection.OUTGOING, TraversalDirection.BOTH)
        go_incoming = plan.expansion_direction in (TraversalDirection.INCOMING, TraversalDirection.BOTH)
        if plan.sub_intent == SubIntent.EXPLAIN_FUNCTION:
            # Explaining a function prioritizes its direct callees and base classes
            go_outgoing = True
            go_incoming = False

        expanded_entity_map: Dict[str, GraphEntityHit] = {}
        edge_keys: Set[Tuple[str, str, str, int]] = set()

        for seed_id in seed_entity_ids:
            if len(expanded_entity_map) >= cfg.max_total_expanded_nodes:
                res.truncated_by_limit = True
                break

            seed_node = db.nodes.get(seed_id)
            if not seed_node:
                continue
            seed_qname = seed_node.properties.get("qualified_name") or seed_node.properties.get("name", seed_id)

            # BFS up to `max_depth` from this seed, capped by `max_neighbors_per_seed`
            queue: collections.deque = collections.deque([(seed_id, 0)])
            visited_local: Set[str] = {seed_id}
            neighbors_for_this_seed = 0

            while queue and neighbors_for_this_seed < cfg.max_neighbors_per_seed:
                if len(expanded_entity_map) >= cfg.max_total_expanded_nodes:
                    res.truncated_by_limit = True
                    break

                cur_id, cur_d = queue.popleft()
                if cur_d >= max_depth:
                    continue
                cur_node = db.nodes.get(cur_id)
                if not cur_node:
                    continue
                cur_qname = cur_node.properties.get("qualified_name") or cur_node.properties.get("name", cur_id)

                candidate_rels = []
                if go_outgoing:
                    for r in db._out_edges.get(cur_id, []):
                        if r.rel_type in allowed_rels:
                            candidate_rels.append(("out", r))
                if go_incoming:
                    for r in db._in_edges.get(cur_id, []):
                        if r.rel_type in allowed_rels:
                            candidate_rels.append(("in", r))

                for dir_tag, rel in candidate_rels:
                    res.edges_explored += 1
                    other_id = rel.target_id if dir_tag == "out" else rel.source_id
                    other_node = db.nodes.get(other_id)
                    if not other_node:
                        continue

                    hop = cur_d + 1
                    is_ext = "ExternalSymbol" in other_node.labels or rel.rel_type.endswith("_EXTERNAL")
                    src_node = cur_node if dir_tag == "out" else other_node
                    dst_node = other_node if dir_tag == "out" else cur_node

                    edge_hit = GraphEdgeHit(
                        source_id=src_node.id,
                        source_name=src_node.properties.get("qualified_name") or src_node.properties.get("name", src_node.id),
                        rel_type=rel.rel_type,
                        target_id=dst_node.id,
                        target_name=dst_node.properties.get("qualified_name") or dst_node.properties.get("name", dst_node.id),
                        line=int(rel.properties.get("line") or src_node.properties.get("def_line") or 1),
                        file_path=rel.properties.get("file_path") or src_node.properties.get("file_path", ""),
                        is_external=is_ext,
                        hop=hop,
                    )
                    ekey = (edge_hit.source_id, edge_hit.rel_type, edge_hit.target_id, edge_hit.line)
                    if ekey not in edge_keys:
                        edge_keys.add(ekey)
                        res.expanded_edges.append(edge_hit)

                    if is_ext or "Entity" not in other_node.labels:
                        continue

                    res.nodes_explored += 1
                    if other_id not in already_seen_entities and other_id not in expanded_entity_map:
                        if len(expanded_entity_map) >= cfg.max_total_expanded_nodes:
                            res.truncated_by_limit = True
                            break
                        if neighbors_for_this_seed >= cfg.max_neighbors_per_seed:
                            res.truncated_by_limit = True
                            break

                        p = other_node.properties
                        linked_chunks = [
                            r_c.target_id
                            for r_c in db._out_edges.get(other_id, [])
                            if r_c.rel_type == "HAS_CHUNK"
                        ]
                        c_ids = list(p.get("chunk_ids") or linked_chunks)
                        rel_desc = (
                            f"called by `{cur_qname}`"
                            if (dir_tag == "out" and rel.rel_type == "CALLS")
                            else (
                                f"calls `{cur_qname}`"
                                if (dir_tag == "in" and rel.rel_type == "CALLS")
                                else f"linked via {rel.rel_type} to `{seed_qname}`"
                            )
                        )
                        ent_hit = GraphEntityHit(
                            id=other_id,
                            name=p.get("name", ""),
                            local_qualname=p.get("local_qualname", ""),
                            qualified_name=p.get("qualified_name", ""),
                            kind=p.get("kind", "function"),
                            language=p.get("language", "python"),
                            file_path=p.get("file_path", ""),
                            start_line=int(p.get("start_line") or 1),
                            end_line=int(p.get("end_line") or 1),
                            def_line=int(p.get("def_line") or 1),
                            header_end_line=int(p.get("header_end_line") or 1),
                            signature=p.get("signature", ""),
                            decorators=list(p.get("decorators") or []),
                            is_async=bool(p.get("is_async", False)),
                            docstring=p.get("docstring"),
                            enclosing_class=p.get("enclosing_class"),
                            enclosing_function=p.get("enclosing_function"),
                            bases=list(p.get("bases") or []),
                            calls=list(p.get("calls") or []),
                            primary_chunk_id=p.get("primary_chunk_id"),
                            chunk_ids=c_ids[:1] if c_ids else [],  # Primary chunk only for expanded neighbors
                            role="direct_neighbor" if hop == 1 else "multi_hop",
                            hop_distance=hop,
                            retrieval_reason=f"Graph expansion ({hop}-hop): {rel_desc}",
                        )
                        expanded_entity_map[other_id] = ent_hit
                        neighbors_for_this_seed += 1

                    if other_id not in visited_local and hop < max_depth:
                        visited_local.add(other_id)
                        queue.append((other_id, hop))

        res.expanded_entities = list(expanded_entity_map.values())
        res.classified_edges = self.classify_edges(res.expanded_edges)

        if res.expanded_entities and self.code_retriever is not None:
            temp_graph_res = GraphRetrievalResult(entities=res.expanded_entities, edges=res.expanded_edges)
            code_res = self.code_retriever.retrieve_chunks(
                temp_graph_res,
                include_all_seed_chunks=False,
                include_parent_headers=False,
            )
            res.expansion_snippets = code_res.snippets

        return res


# ════════════════════════════════════════════════════════════════════════════
# 4. CONFIGURABLE RERANKING & CONTEXT-BUDGET SELECTION
# ════════════════════════════════════════════════════════════════════════════

class Reranker(Protocol):
    """Configurable interface for reranking fused chunk candidates."""

    def rerank(
        self,
        query: str,
        plan: HybridQueryPlan,
        candidates: Sequence[FusedChunkCandidate],
    ) -> List[FusedChunkCandidate]:
        """Compute `rerank_score` and updated `final_score` on `candidates`."""
        ...


@dataclass(frozen=True)
class SelectionConfig:
    """Configuration for reranking and final evidence selection."""

    enable_reranker: bool = True
    max_rerank_candidates: int = 25
    max_chunks: int = 12
    max_context_chars: int = 16000
    max_context_tokens: Optional[int] = None   # Optional token budget (estimated at ~4 chars/token if set)
    max_chunks_per_file_for_broad: int = 3
    diversity_file_bonus: float = 0.0025
    dependency_coverage_bonus: float = 0.0040
    deduplicate_identical_content: bool = True


class IntentAwareReranker:
    """Lightweight, zero-dependency cross-signal reranker for code chunks.

    Scores the top `max_rerank_candidates` fused chunks using:
    - Base RRF score (`cand.rrf_score`)
    - Exact query symbol / qualified name alignment
    - Query sub-token coverage in symbol name, signature, and docstring/comments
    - Intent-specific role alignment (e.g., direct callers/callees for call hierarchy,
      complete function bodies for explanations, class headers/definitions for inheritance)
    - Multi-source corroboration bonus (bounded so multi-retriever agreement is treated
      as helpful evidence rather than overriding direct symbol relevance)
    """

    def rerank(
        self,
        query: str,
        plan: HybridQueryPlan,
        candidates: Sequence[FusedChunkCandidate],
    ) -> List[FusedChunkCandidate]:
        if not candidates:
            return []

        q_terms = set(tokenize_code_text(query, drop_stopwords=True, include_stems=True))
        spec = plan.spec
        target_sym = (spec.target_symbol or "").lower()
        target_qname = (spec.qualified_name or "").lower()

        reranked: List[FusedChunkCandidate] = []
        for cand in candidates:
            bonus = 0.0

            # 1. Exact target symbol or qualified name match
            c_qname = (cand.qualified_name or "").lower()
            c_sym = (cand.symbol_name or (c_qname.split(".")[-1] if c_qname else "")).lower()
            if target_qname and c_qname == target_qname:
                bonus += 0.025
            elif target_sym and (c_sym == target_sym or c_qname.endswith("." + target_sym)):
                bonus += 0.018

            # 2. Sub-token overlap with signature and symbol
            if q_terms:
                sig_and_sym_tokens = set(
                    tokenize_code_text(
                        f"{cand.qualified_name or ''} {cand.signature or ''}",
                        drop_stopwords=True,
                        include_stems=True,
                    )
                )
                overlap = len(q_terms & sig_and_sym_tokens)
                if overlap > 0:
                    bonus += min(0.012, 0.0035 * overlap)

            # 3. Intent alignment
            if plan.sub_intent in (SubIntent.EXPLAIN_FUNCTION, SubIntent.BEHAVIOR_IMPLEMENTATION):
                if cand.chunk_type in ("function", "method") and cand.strategy == "complete_entity":
                    bonus += 0.006
            elif plan.sub_intent == SubIntent.CALL_HIERARCHY:
                if cand.min_hop_distance == 1 and "graph" in cand.retrieval_sources:
                    bonus += 0.010
            elif plan.sub_intent == SubIntent.BROAD_ARCHITECTURE:
                if cand.chunk_type in ("class", "header", "module_code"):
                    bonus += 0.005

            # 4. Modest corroboration bonus when independent retrievers agree (capped)
            distinct_primary_sources = {
                s for s in cand.retrieval_sources if s in ("graph", "keyword", "vector")
            }
            if len(distinct_primary_sources) >= 2 and not cand.is_low_confidence:
                bonus += 0.004 * (len(distinct_primary_sources) - 1)

            # 5. Penalty for low-confidence candidates
            if cand.is_low_confidence:
                bonus -= 0.008

            cand.rerank_score = round(cand.rrf_score + bonus, 6)
            cand.final_score = cand.rerank_score
            reranked.append(cand)

        reranked.sort(
            key=lambda c: (
                -round(c.final_score, 8),
                0 if not c.is_low_confidence else 1,
                c.min_hop_distance,
                0 if c.is_primary_chunk else 1,
                c.file_path,
                c.start_line,
            )
        )
        return reranked


# ════════════════════════════════════════════════════════════════════════════
# 5. HYBRID QUERY CONTEXT & ORCHESTRATOR
# ════════════════════════════════════════════════════════════════════════════

@dataclass
class HybridRetrievalMetrics(RetrievalMetrics):
    """Extended telemetry including keyword, vector, fusion, expansion, and reranking timings."""

    keyword_retrieval_ms: float = 0.0
    vector_retrieval_ms: float = 0.0
    fusion_ms: float = 0.0
    graph_expansion_ms: float = 0.0
    reranking_ms: float = 0.0
    keyword_hits_count: int = 0
    vector_hits_count: int = 0
    graph_Expansion_nodes_added: int = 0
    confirmed_edges_count: int = 0
    uncertain_edges_count: int = 0


@dataclass
class HybridQueryContext(QueryContext):
    """Extended `QueryContext` carrying hybrid provenance, plan details, and relationship confidence.

    Subclasses `QueryContext` so any existing `AnswerGenerator` works without modification.
    """

    hybrid_plan: Optional[HybridQueryPlan] = None
    fused_candidates: List[FusedChunkCandidate] = field(default_factory=list)
    confirmed_relationships: List[ClassifiedGraphEdge] = field(default_factory=list)
    uncertain_relationships: List[ClassifiedGraphEdge] = field(default_factory=list)
    candidate_provenance: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    retrieval_confidence: str = "high"  # "high" | "moderate" | "weak" | "empty"

    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base["hybrid_plan"] = self.hybrid_plan.to_dict() if self.hybrid_plan else None
        base["retrieval_confidence"] = self.retrieval_confidence
        base["confirmed_relationships"] = [r.to_dict() for r in self.confirmed_relationships]
        base["uncertain_relationships"] = [r.to_dict() for r in self.uncertain_relationships]
        base["candidate_provenance"] = dict(self.candidate_provenance)
        return base

    def format_for_llm(self) -> str:
        """Render the hybrid evidence package for answer generation.

        Strictly separates:
        1. Query Plan & Retrieval Provenance Summary
        2. Graph-Derived Structural Evidence (Confirmed vs Uncertain Relationships & Paths)
        3. Verified Source-Code Snippets (Exact Repository Slices with Origin & Line Ranges)
        4. Ambiguities, Unresolved References & Limitations
        """
        active_methods: List[str] = []
        if self.hybrid_plan:
            if self.hybrid_plan.use_graph_retrieval:
                active_methods.append("graph")
            if self.hybrid_plan.use_keyword_retrieval:
                active_methods.append("keyword(BM25F)")
            if self.hybrid_plan.use_vector_retrieval:
                active_methods.append("vector(semantic)")
            if self.hybrid_plan.perform_graph_expansion:
                active_methods.append("graph_expansion")

        sections: List[str] = [
            "# Code Intelligence Hybrid GraphRAG Context",
            f"- **Question**: {self.question}",
            f"- **Interpreted Intent**: `{self.query_spec.intent.value}`"
            + (f" / `{self.hybrid_plan.sub_intent.value}`" if self.hybrid_plan else "")
            + f" (confidence=`{self.retrieval_confidence}`)",
            f"- **Active Retrieval Channels**: {', '.join(active_methods) if active_methods else 'graph'}",
        ]
        if self.target_symbols:
            t_summary = ", ".join(
                f"`{t['qualified_name']}` ({t['kind']} in `{t['file_path']}:L{t['start_line']}-L{t['end_line']}`)"
                for t in self.target_symbols
            )
            sections.append(f"- **Resolved Target Symbol(s)**: {t_summary}")

        # Section 1: Graph-Derived Structural Evidence (Confirmed vs Uncertain)
        sections.append("\n## 1. Graph-Derived Structural Evidence (Relationships & Paths)")
        if (
            not self.confirmed_relationships
            and not self.uncertain_relationships
            and not self.graph_edges
            and not self.graph_paths
            and not self.modules
        ):
            sections.append("No matching graph relationships or paths were found.")
        else:
            if self.modules:
                sections.append("### Modules / Files")
                for m in self.modules:
                    doc_note = f" — {m.docstring.splitlines()[0]}" if m.docstring else ""
                    sections.append(f"- `{m.file_path}` (`{m.module_name}`, {m.language}, {m.line_count} lines){doc_note}")
            if self.graph_paths:
                sections.append("### Multi-Hop Dependency Paths")
                for p in self.graph_paths:
                    sections.append(f"- ({p.hop_distance} hop{'s' if p.hop_distance != 1 else ''}) `{p.summary}`")
            if self.confirmed_relationships:
                sections.append("### Confirmed Graph Relationships (Static Repository Edges)")
                for ce in self.confirmed_relationships[:35]:
                    sections.append(f"- [hop {ce.edge.hop}] `{ce.format_readable()}`")
            elif self.graph_edges and not self.uncertain_relationships:
                sections.append("### Direct & Transitive Graph Relationships")
                for e in self.graph_edges[:35]:
                    sections.append(f"- [hop {e.hop}] `{e.format_readable()}`")
            if self.uncertain_relationships:
                sections.append(
                    "### Uncertain / Unverified Relationships (External or Ambiguous Targets — Do Not Treat as Confirmed Facts)"
                )
                for ue in self.uncertain_relationships[:25]:
                    sections.append(f"- [hop {ue.edge.hop}] `{ue.format_readable()}`")

        # Section 2: Verified Source-Code Snippets (Kept Strictly Separate from Summaries)
        sections.append("\n## 2. Verified Source-Code Snippets (Exact Repository Slices)")
        if not self.snippets:
            sections.append("No source-code chunks were retrieved.")
        else:
            for idx, s in enumerate(self.snippets, start=1):
                prov = self.candidate_provenance.get(s.chunk_id, {})
                origin = prov.get("origin_label") or "graph"
                rrf_val = prov.get("rrf_score", 0.0)
                reasons = "; ".join(s.retrieval_reasons) if s.retrieval_reasons else "Hybrid match"
                sig_line = f" | **Signature**: `{s.signature}`" if s.signature else ""
                sections.append(
                    f"### Snippet {idx}: `{s.chunk_id}` (`{s.file_path}:L{s.start_line}-L{s.end_line}`, "
                    f"origin=`{origin}`, RRF={rrf_val:.4f}, score={s.relevance_score:.4f})\n"
                    f"- **Symbol**: `{s.qualified_name or '<module>'}` | **Role**: `{s.chunk_type}` (`{s.strategy}`){sig_line}\n"
                    f"- **Provenance**: {reasons}\n"
                    f"```{s.language}\n{s.text.rstrip()}\n```"
                )

        # Section 3: Ambiguities, Unresolved References & Retrieval Limitations
        if (
            self.ambiguous_symbols
            or self.unresolved_symbols
            or self.missing_chunks
            or self.stale_references
            or self.truncated_chunk_ids
            or self.limitations
            or self.retrieval_confidence in ("weak", "empty")
        ):
            sections.append("\n## 3. Ambiguities, Unresolved References & Limitations")
            if self.retrieval_confidence in ("weak", "empty"):
                sections.append(
                    f"- **Retrieval Confidence Warning (`{self.retrieval_confidence}`)**: "
                    "Retrieved evidence has low lexical/semantic agreement with the query. "
                    "Do not invent code or relationships not shown above."
                )
            if self.unresolved_symbols:
                sections.append(f"- **Unresolved Symbols**: {', '.join(f'`{u}`' for u in self.unresolved_symbols)}")
            if self.ambiguous_symbols:
                cands = ", ".join(
                    f"`{a['qualified_name']}` (`{a['file_path']}:L{a['start_line']}`)"
                    for a in self.ambiguous_symbols
                )
                sections.append(f"- **Ambiguous Symbol Candidates**: {cands}")
            if self.missing_chunks:
                sections.append(f"- **Missing Source Chunks**: {', '.join(f'`{m}`' for m in self.missing_chunks)}")
            if self.stale_references:
                sections.append(f"- **Stale Source References**: {', '.join(self.stale_references)}")
            if self.truncated_chunk_ids:
                sections.append(
                    f"- **Truncated Chunks (Budget Reached)**: {len(self.truncated_chunk_ids)} additional chunk(s) "
                    f"omitted ({', '.join(f'`{c}`' for c in self.truncated_chunk_ids[:5])})"
                )
            for lim in self.limitations:
                sections.append(f"- **Note**: {lim}")

        return "\n".join(sections)


@dataclass(frozen=True)
class HybridOrchestratorConfig:
    """Master configuration for `HybridRetrievalOrchestrator`."""

    fusion: FusionConfig = field(default_factory=FusionConfig)
    expansion: GraphExpansionConfig = field(default_factory=GraphExpansionConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    keyword_top_k: int = 15
    vector_top_k: int = 15
    enable_parallel_retrieval: bool = True
    use_llm_for_ambiguous_queries: bool = True
    include_parent_headers: bool = True


class HybridRetrievalOrchestrator:
    """Orchestrates Graph, Keyword (BM25F), and Semantic Vector retrieval with RRF fusion and graph expansion."""

    def __init__(
        self,
        *,
        memory_db: Optional[InMemoryGraphDB] = None,
        driver: Any = None,
        repository_index: Optional[RepositoryIndex] = None,
        repo_root: Optional[str] = None,
        graph_retriever: Optional[GraphRetriever] = None,
        code_retriever: Optional[CodeRetriever] = None,
        keyword_retriever: Optional[KeywordRetriever] = None,
        vector_retriever: Optional[VectorRetriever] = None,
        planner: Optional[HybridQueryPlanner] = None,
        reranker: Optional[Reranker] = None,
        answer_generator: Optional[AnswerGenerator] = None,
        llm_provider: Optional[LLMProvider] = None,
        config: Optional[HybridOrchestratorConfig] = None,
        database: str = "neo4j",
        timeout_seconds: float = 10.0,
    ) -> None:
        self.config = config or HybridOrchestratorConfig()
        self.memory_db = memory_db
        self.driver = driver
        self.repository_index = repository_index
        self.repo_root = repo_root
        self.answer_generator = answer_generator

        # 1. Initialize or reuse GraphRetriever and CodeRetriever
        self.graph_retriever = graph_retriever or (
            GraphRetriever(
                memory_db=memory_db,
                driver=driver,
                database=database,
                timeout_seconds=timeout_seconds,
            )
            if (memory_db is not None or driver is not None)
            else None
        )
        self.code_retriever = code_retriever or (
            CodeRetriever(
                repository_index=repository_index,
                memory_db=memory_db,
                driver=driver,
                database=database,
                repo_root=repo_root,
            )
            if (repository_index is not None or memory_db is not None or driver is not None)
            else None
        )

        # 2. Initialize or reuse KeywordRetriever & VectorRetriever
        self.keyword_retriever = keyword_retriever or (
            KeywordRetriever(repository_index=repository_index, memory_db=memory_db)
            if (repository_index is not None or memory_db is not None)
            else None
        )
        self.vector_retriever = vector_retriever or (
            VectorRetriever(repository_index=repository_index, memory_db=memory_db, repo_root=repo_root)
            if (repository_index is not None or memory_db is not None)
            else None
        )

        # 3. Collect known symbols & files for deterministic anchor detection
        known_symbols: List[str] = []
        known_files: List[str] = []
        if repository_index is not None:
            for e in repository_index.entities:
                known_symbols.extend([e.name, e.local_qualname, e.qualified_name])
            for m in repository_index.modules:
                known_files.append(m.file_path)
        elif memory_db is not None:
            for node in memory_db.nodes.values():
                if "Entity" in node.labels:
                    for k in ("name", "local_qualname", "qualified_name"):
                        val = node.properties.get(k)
                        if val:
                            known_symbols.append(val)
                elif "Module" in node.labels:
                    fp = node.properties.get("file_path")
                    if fp:
                        known_files.append(fp)

        self.planner = planner or HybridQueryPlanner(
            llm_provider=llm_provider,
            known_symbols=known_symbols,
            known_files=known_files,
            use_llm_for_ambiguous=self.config.use_llm_for_ambiguous_queries,
        )
        self.fusion = ReciprocalRankFusion(config=self.config.fusion)
        self.expander = GraphContextExpander(
            memory_db=memory_db,
            repository_index=repository_index,
            code_retriever=self.code_retriever,
            config=self.config.expansion,
        )
        self.reranker: Optional[Reranker] = (
            reranker
            if reranker is not None
            else (IntentAwareReranker() if self.config.selection.enable_reranker else None)
        )
        self.context_builder = ContextBuilder(
            config=ContextConfig(
                max_chunks=self.config.selection.max_chunks,
                max_context_chars=self.config.selection.max_context_chars,
                include_parent_headers=self.config.include_parent_headers,
            )
        )

    # ── Main Retrieval Entry Point ───────────────────────────────────────────

    def retrieve(
        self,
        question: str,
        *,
        spec_override: Optional[QuerySpec] = None,
        plan_override: Optional[HybridQueryPlan] = None,
    ) -> HybridQueryContext:
        """Execute hybrid query planning, selective retrieval, RRF fusion, graph expansion, reranking, and context assembly."""
        t_start = time.perf_counter()

        # 1. Query Planning
        t0 = time.perf_counter()
        if plan_override is not None:
            plan = plan_override
        else:
            plan = self.planner.plan(
                question,
                spec_override=spec_override,
                graph_available=(self.graph_retriever is not None),
                keyword_available=(self.keyword_retriever is not None),
                vector_available=(self.vector_retriever is not None),
            )
        planning_ms = (time.perf_counter() - t0) * 1000.0
        spec = plan.spec

        # 2. Execute Active Retrievers (in parallel when safe & beneficial)
        graph_result = GraphRetrievalResult()
        code_result = CodeRetrievalResult()
        kw_result = KeywordRetrievalResult(query=question, normalized_terms=[])
        vec_result = VectorRetrievalResult(query=question, model_name="", dimensions=0)

        kw_k = max(3, self.config.keyword_top_k // 2) if plan.conservative_mode else self.config.keyword_top_k
        vec_k = max(3, self.config.vector_top_k // 2) if plan.conservative_mode else self.config.vector_top_k

        def _run_graph() -> Tuple[GraphRetrievalResult, CodeRetrievalResult]:
            if not plan.use_graph_retrieval or self.graph_retriever is None or plan.graph_plan is None:
                return GraphRetrievalResult(), CodeRetrievalResult()
            g_res = self.graph_retriever.execute_plan(plan.graph_plan)
            c_res = (
                self.code_retriever.retrieve_chunks(
                    g_res,
                    include_all_seed_chunks=True,
                    include_parent_headers=self.config.include_parent_headers,
                )
                if (self.code_retriever is not None and spec.include_source)
                else CodeRetrievalResult()
            )
            return g_res, c_res

        def _run_keyword() -> KeywordRetrievalResult:
            if not plan.use_keyword_retrieval or self.keyword_retriever is None:
                return KeywordRetrievalResult(query=question, normalized_terms=[])
            return self.keyword_retriever.search(
                question,
                limit=kw_k,
                file_constraint=spec.file_constraint,
            )

        def _run_vector() -> VectorRetrievalResult:
            if not plan.use_vector_retrieval or self.vector_retriever is None:
                return VectorRetrievalResult(query=question, model_name="", dimensions=0)
            return self.vector_retriever.search(
                question,
                top_k=vec_k,
                file_constraint=spec.file_constraint,
            )

        active_count = sum([
            bool(plan.use_graph_retrieval and self.graph_retriever),
            bool(plan.use_keyword_retrieval and self.keyword_retriever),
            bool(plan.use_vector_retrieval and self.vector_retriever),
        ])

        if self.config.enable_parallel_retrieval and active_count >= 2:
            with ThreadPoolExecutor(max_workers=3) as pool:
                fut_g = pool.submit(_run_graph) if plan.use_graph_retrieval else None
                fut_k = pool.submit(_run_keyword) if plan.use_keyword_retrieval else None
                fut_v = pool.submit(_run_vector) if plan.use_vector_retrieval else None
                if fut_g is not None:
                    graph_result, code_result = fut_g.result()
                if fut_k is not None:
                    kw_result = fut_k.result()
                if fut_v is not None:
                    vec_result = fut_v.result()
        else:
            if plan.use_graph_retrieval:
                graph_result, code_result = _run_graph()
            if plan.use_keyword_retrieval:
                kw_result = _run_keyword()
            if plan.use_vector_retrieval:
                vec_result = _run_vector()

        # 2b. Lexical Fallback for Symbol-Anchored Queries if Graph Found No Seed Entities
        if (
            plan.use_graph_retrieval
            and not graph_result.seed_entities
            and not code_result.snippets
            and not plan.use_keyword_retrieval
            and self.keyword_retriever is not None
        ):
            kw_result = self.keyword_retriever.search(
                spec.qualified_name or spec.target_symbol or question,
                limit=kw_k,
                file_constraint=spec.file_constraint,
            )

        # 3. Initial Candidate Fusion (Graph + Keyword + Vector) via RRF
        t_fuse0 = time.perf_counter()
        initial_fused = self.fusion.fuse(
            graph_snippets=code_result.snippets,
            keyword_hits=kw_result.hits,
            vector_hits=vec_result.hits,
            expansion_snippets=(),
        )
        fusion_ms = (time.perf_counter() - t_fuse0) * 1000.0

        # 4. Map Conceptual / Lexical / Vector Chunk Hits Back to Graph Entities & Expand
        t_exp0 = time.perf_counter()
        expansion_result = GraphExpansionResult()
        if (
            plan.perform_graph_expansion
            and not plan.conservative_mode
            and initial_fused
            and self.memory_db is not None
        ):
            # Only expand from candidates that are not marked low-confidence
            confident_seeds = [c for c in initial_fused if not c.is_low_confidence]
            existing_eids = {e.id for e in graph_result.entities}
            # Also populate seed entities in graph_result from the top candidate chunks' owning entities
            self._populate_graph_entities_from_chunks(confident_seeds[: self.config.expansion.max_seed_entities], graph_result)
            expansion_result = self.expander.expand_from_candidates(
                confident_seeds,
                plan=plan,
                existing_entity_ids=existing_eids,
            )
            if expansion_result.expansion_snippets:
                t_fuse1 = time.perf_counter()
                initial_fused = self.fusion.fuse(
                    graph_snippets=code_result.snippets,
                    keyword_hits=kw_result.hits,
                    vector_hits=vec_result.hits,
                    expansion_snippets=expansion_result.expansion_snippets,
                )
                fusion_ms += (time.perf_counter() - t_fuse1) * 1000.0
        elif initial_fused and not graph_result.entities and self.memory_db is not None:
            # Link top fused chunks to their graph entities even when expansion is off
            self._populate_graph_entities_from_chunks(initial_fused[:5], graph_result)

        expansion_ms = (time.perf_counter() - t_exp0) * 1000.0

        # 5. Reranking (Bounded to top `max_rerank_candidates`)
        t_rerank0 = time.perf_counter()
        if self.reranker is not None and initial_fused:
            max_rr = self.config.selection.max_rerank_candidates
            head_cands = initial_fused[:max_rr]
            tail_cands = initial_fused[max_rr:]
            reranked_head = self.reranker.rerank(question, plan, head_cands)
            fused_candidates = reranked_head + tail_cands
        else:
            fused_candidates = initial_fused
        rerank_ms = (time.perf_counter() - t_rerank0) * 1000.0

        # 6. Final Evidence Selection (Relevance + Intent + Diversity + Dependency Coverage + Context Budget)
        t_asm0 = time.perf_counter()
        selected_candidates, truncated_ids = self._select_final_candidates(
            fused_candidates=fused_candidates,
            plan=plan,
            graph_result=graph_result,
            expansion_result=expansion_result,
        )

        # Optionally attach parent HEADER chunks for split methods/bodies if within budget
        selected_snippets = [c.to_code_snippet() for c in selected_candidates]
        if self.config.include_parent_headers:
            selected_snippets = self._attach_missing_parent_headers(selected_snippets, selected_candidates)

        # 7. Merge & Classify All Graph Edges (Confirmed vs Uncertain)
        all_edges: List[GraphEdgeHit] = list(graph_result.edges)
        existing_edge_keys = {(e.source_id, e.rel_type, e.target_id, e.line) for e in all_edges}
        for exp_e in expansion_result.expanded_edges:
            ek = (exp_e.source_id, exp_e.rel_type, exp_e.target_id, exp_e.line)
            if ek not in existing_edge_keys:
                existing_edge_keys.add(ek)
                all_edges.append(exp_e)

        classified_all = self.expander.classify_edges(all_edges)
        confirmed_rels = [ce for ce in classified_all if ce.confidence == RelationshipConfidence.CONFIRMED]
        uncertain_rels = [ce for ce in classified_all if ce.confidence == RelationshipConfidence.UNCERTAIN]

        # 8. Assess Overall Retrieval Confidence & Collect Limitations
        missing_chunks = list(
            dict.fromkeys(code_result.missing_chunk_ids + vec_result.missing_chunk_ids)
        )
        stale_refs = list(dict.fromkeys(code_result.stale_references))
        retrieval_confidence, limitations = self._assess_confidence_and_limitations(
            plan=plan,
            selected_candidates=selected_candidates,
            graph_result=graph_result,
            expansion_result=expansion_result,
            uncertain_rels=uncertain_rels,
            missing_chunks=missing_chunks,
            stale_refs=stale_refs,
        )

        # Build provenance lookup table for every selected snippet
        candidate_provenance: Dict[str, Dict[str, Any]] = {}
        for cand in selected_candidates:
            candidate_provenance[cand.chunk_id] = {
                "origin_label": cand.origin_label,
                "retrieval_sources": list(cand.retrieval_sources),
                "ranks_by_source": dict(cand.ranks_by_source),
                "raw_scores_by_source": {k: round(v, 4) for k, v in cand.raw_scores_by_source.items()},
                "rrf_score": round(cand.rrf_score, 6),
                "rerank_score": round(cand.rerank_score, 6) if cand.rerank_score is not None else None,
                "final_score": round(cand.final_score, 6),
                "is_low_confidence": cand.is_low_confidence,
            }
        # Ensure any attached parent header snippet also has provenance recorded
        for snip in selected_snippets:
            if snip.chunk_id not in candidate_provenance:
                candidate_provenance[snip.chunk_id] = {
                    "origin_label": "parent_header",
                    "retrieval_sources": ["parent_header"],
                    "ranks_by_source": {},
                    "raw_scores_by_source": {},
                    "rrf_score": 0.0,
                    "rerank_score": None,
                    "final_score": snip.relevance_score,
                    "is_low_confidence": False,
                }

        used_chars = sum(len(s.text) for s in selected_snippets)
        assembly_ms = (time.perf_counter() - t_asm0) * 1000.0
        total_ms = (time.perf_counter() - t_start) * 1000.0

        metrics = HybridRetrievalMetrics(
            query_understanding_ms=0.0,
            query_planning_ms=planning_ms,
            graph_execution_ms=graph_result.execution_time_ms,
            source_retrieval_ms=code_result.retrieval_time_ms,
            context_assembly_ms=assembly_ms,
            total_ms=total_ms,
            nodes_explored=graph_result.nodes_explored + expansion_result.nodes_explored,
            edges_explored=graph_result.edges_explored + expansion_result.edges_explored,
            chunks_retrieved=len(fused_candidates),
            chunks_selected=len(selected_snippets),
            chunks_truncated=len(truncated_ids),
            context_chars=used_chars,
            unresolved_references=(
                len(graph_result.unresolved_targets) + len(missing_chunks) + len(stale_refs)
            ),
            keyword_retrieval_ms=kw_result.retrieval_time_ms,
            vector_retrieval_ms=vec_result.retrieval_time_ms,
            fusion_ms=fusion_ms,
            graph_expansion_ms=expansion_ms,
            reranking_ms=rerank_ms,
            keyword_hits_count=len(kw_result.hits),
            vector_hits_count=len(vec_result.hits),
            graph_Expansion_nodes_added=len(expansion_result.expanded_entities),
            confirmed_edges_count=len(confirmed_rels),
            uncertain_edges_count=len(uncertain_rels),
        )

        return HybridQueryContext(
            question=question,
            query_spec=spec,
            target_symbols=[e.to_dict() for e in graph_result.seed_entities],
            snippets=selected_snippets,
            graph_edges=all_edges,
            graph_paths=graph_result.paths,
            modules=graph_result.modules,
            external_dependencies=graph_result.external_symbols,
            ambiguous_symbols=[e.to_dict() for e in graph_result.ambiguous_candidates],
            unresolved_symbols=graph_result.unresolved_targets,
            missing_chunks=missing_chunks,
            stale_references=stale_refs,
            truncated_chunk_ids=truncated_ids,
            limitations=limitations,
            executed_queries=graph_result.executed_queries,
            metrics=metrics,
            hybrid_plan=plan,
            fused_candidates=fused_candidates,
            confirmed_relationships=confirmed_rels,
            uncertain_relationships=uncertain_rels,
            candidate_provenance=candidate_provenance,
            retrieval_confidence=retrieval_confidence,
        )

    def query(self, question: str) -> Dict[str, Any]:
        """Run hybrid retrieval and pass the resulting `HybridQueryContext` to `answer_generator` if configured."""
        context = self.retrieve(question)
        answer: Optional[str] = None
        if self.answer_generator is not None:
            answer = self.answer_generator.generate_answer(context)
        return {
            "context": context,
            "formatted_prompt": context.format_for_llm(),
            "answer": answer,
        }

    # ── Internal Helper Methods ──────────────────────────────────────────────

    def _populate_graph_entities_from_chunks(
        self,
        candidates: Sequence[FusedChunkCandidate],
        graph_result: GraphRetrievalResult,
    ) -> None:
        """Link candidate chunks to their corresponding `:Entity` nodes and internal edges in `InMemoryGraphDB`."""
        if self.memory_db is None:
            return
        db = self.memory_db
        existing_ids = {e.id for e in graph_result.entities}
        existing_seed_ids = {e.id for e in graph_result.seed_entities}
        existing_edges = {(e.source_id, e.rel_type, e.target_id, e.line) for e in graph_result.edges}

        matched_eids: List[str] = []
        for cand in candidates:
            for eid in cand.entity_ids:
                node = db.nodes.get(eid)
                if node is not None and "Entity" in node.labels:
                    matched_eids.append(eid)
                    if eid not in existing_ids:
                        p = node.properties
                        ent_hit = GraphEntityHit(
                            id=eid,
                            name=p.get("name", ""),
                            local_qualname=p.get("local_qualname", ""),
                            qualified_name=p.get("qualified_name", ""),
                            kind=p.get("kind", "function"),
                            language=p.get("language", "python"),
                            file_path=p.get("file_path", ""),
                            start_line=int(p.get("start_line") or 1),
                            end_line=int(p.get("end_line") or 1),
                            def_line=int(p.get("def_line") or 1),
                            header_end_line=int(p.get("header_end_line") or 1),
                            signature=p.get("signature", ""),
                            decorators=list(p.get("decorators") or []),
                            is_async=bool(p.get("is_async", False)),
                            docstring=p.get("docstring"),
                            enclosing_class=p.get("enclosing_class"),
                            enclosing_function=p.get("enclosing_function"),
                            bases=list(p.get("bases") or []),
                            calls=list(p.get("calls") or []),
                            primary_chunk_id=p.get("primary_chunk_id"),
                            chunk_ids=list(p.get("chunk_ids") or [cand.chunk_id]),
                            role="seed",
                            hop_distance=0,
                            retrieval_reason=f"Linked graph entity for candidate chunk `{cand.chunk_id}`",
                        )
                        graph_result.entities.append(ent_hit)
                        existing_ids.add(eid)
                        if eid not in existing_seed_ids:
                            graph_result.seed_entities.append(ent_hit)
                            existing_seed_ids.add(eid)

        # Also surface direct relationships between any of the matched entities
        matched_set = set(matched_eids)
        for eid in matched_eids:
            s_node = db.nodes.get(eid)
            if not s_node:
                continue
            for rel in db._out_edges.get(eid, []):
                if rel.rel_type in ("CALLS", "INHERITS", "CALLS_EXTERNAL", "INHERITS_EXTERNAL"):
                    t_node = db.nodes.get(rel.target_id)
                    if not t_node:
                        continue
                    is_ext = "ExternalSymbol" in t_node.labels or rel.rel_type.endswith("_EXTERNAL")
                    if rel.target_id in matched_set or is_ext:
                        ek = (eid, rel.rel_type, rel.target_id, int(rel.properties.get("line") or 1))
                        if ek not in existing_edges:
                            existing_edges.add(ek)
                            graph_result.edges.append(
                                GraphEdgeHit(
                                    source_id=eid,
                                    source_name=s_node.properties.get("qualified_name") or s_node.properties.get("name", eid),
                                    rel_type=rel.rel_type,
                                    target_id=rel.target_id,
                                    target_name=t_node.properties.get("qualified_name") or t_node.properties.get("name", rel.target_id),
                                    line=int(rel.properties.get("line") or s_node.properties.get("def_line") or 1),
                                    file_path=rel.properties.get("file_path") or s_node.properties.get("file_path", ""),
                                    is_external=is_ext,
                                    hop=1,
                                )
                            )

    def _select_final_candidates(
        self,
        *,
        fused_candidates: Sequence[FusedChunkCandidate],
        plan: HybridQueryPlan,
        graph_result: GraphRetrievalResult,
        expansion_result: GraphExpansionResult,
    ) -> Tuple[List[FusedChunkCandidate], List[str]]:
        """Select final evidence chunks using relevance, intent, file diversity, dependency coverage, and budget."""
        sel_cfg = self.config.selection
        char_budget = sel_cfg.max_context_chars
        if sel_cfg.max_context_tokens is not None and sel_cfg.max_context_tokens > 0:
            char_budget = min(char_budget, sel_cfg.max_context_tokens * 4)

        max_chunks = max(1, sel_cfg.max_chunks)
        if plan.conservative_mode:
            max_chunks = min(max_chunks, 5)

        # Collect important dependency entity IDs (direct 1-hop callees/callers/bases of seed entities)
        important_dep_entities: Set[str] = set()
        for ent in graph_result.entities:
            if ent.hop_distance == 1:
                important_dep_entities.add(ent.id)
        for ent in expansion_result.expanded_entities:
            if ent.hop_distance == 1:
                important_dep_entities.add(ent.id)

        # Greedy diversity- and dependency-aware selection over the candidate pool
        remaining = list(fused_candidates)
        selected: List[FusedChunkCandidate] = []
        truncated_ids: List[str] = []
        seen_files: Counter[str] = collections.Counter()
        covered_dep_entities: Set[str] = set()
        seen_content_hashes: Set[str] = set()
        used_chars = 0

        prefer_diversity = plan.sub_intent in (
            SubIntent.BROAD_ARCHITECTURE,
            SubIntent.BEHAVIOR_IMPLEMENTATION,
            SubIntent.GENERAL_UNDERSTANDING,
            SubIntent.AMBIGUOUS_BROAD,
        ) and not plan.spec.file_constraint

        while remaining:
            # Re-evaluate dynamic utility for the next slot
            best_idx = 0
            best_utility = -1e9
            for idx, cand in enumerate(remaining):
                utility = cand.final_score
                if prefer_diversity:
                    if seen_files[cand.file_path] == 0:
                        utility += sel_cfg.diversity_file_bonus
                    elif seen_files[cand.file_path] >= sel_cfg.max_chunks_per_file_for_broad:
                        utility -= sel_cfg.diversity_file_bonus * 2.0
                if any(eid in important_dep_entities and eid not in covered_dep_entities for eid in cand.entity_ids):
                    utility += sel_cfg.dependency_coverage_bonus
                if utility > best_utility:
                    best_utility = utility
                    best_idx = idx

            cand = remaining.pop(best_idx)

            # Content hash deduplication
            c_hash = hashlib.sha256(cand.text.strip().encode("utf-8", "surrogatepass")).hexdigest()[:16]
            if sel_cfg.deduplicate_identical_content and c_hash in seen_content_hashes:
                continue

            c_len = len(cand.text)
            if len(selected) >= max_chunks:
                truncated_ids.append(cand.chunk_id)
                continue
            if selected and (used_chars + c_len > char_budget):
                truncated_ids.append(cand.chunk_id)
                continue
            # Even for the very first chunk, if a strict budget is smaller than the chunk and there are smaller chunks available:
            if not selected and c_len > char_budget and any(len(other.text) <= char_budget for other in remaining):
                truncated_ids.append(cand.chunk_id)
                continue

            selected.append(cand)
            seen_files[cand.file_path] += 1
            seen_content_hashes.add(c_hash)
            used_chars += c_len
            for eid in cand.entity_ids:
                if eid in important_dep_entities:
                    covered_dep_entities.add(eid)

        return selected, truncated_ids

    def _attach_missing_parent_headers(
        self,
        snippets: List[RetrievedCodeSnippet],
        selected_candidates: Sequence[FusedChunkCandidate],
    ) -> List[RetrievedCodeSnippet]:
        """Pull in parent `@header` chunks for split method/body chunks if budget allows."""
        if self.code_retriever is None:
            return snippets
        sel_cfg = self.config.selection
        char_budget = sel_cfg.max_context_chars
        if sel_cfg.max_context_tokens is not None and sel_cfg.max_context_tokens > 0:
            char_budget = min(char_budget, sel_cfg.max_context_tokens * 4)

        existing_ids = {s.chunk_id for s in snippets}
        used_chars = sum(len(s.text) for s in snippets)
        out = list(snippets)

        for cand in selected_candidates:
            pid = cand.parent_chunk_id
            if not pid or pid in existing_ids or len(out) >= sel_cfg.max_chunks:
                continue
            ch = self.code_retriever.chunk_map.get(pid)
            if ch is not None and ch.text and (used_chars + len(ch.text) <= char_budget):
                existing_ids.add(pid)
                used_chars += len(ch.text)
                out.append(
                    RetrievedCodeSnippet(
                        chunk_id=ch.id,
                        file_path=ch.file_path,
                        language=ch.metadata.language,
                        chunk_type=ch.chunk_type.value,
                        strategy=ch.metadata.strategy.value,
                        start_line=ch.start_line,
                        end_line=ch.end_line,
                        text=ch.text,
                        context_header=ch.context_header,
                        qualified_name=ch.qualified_name,
                        signature=ch.metadata.signature,
                        parent_chunk_id=ch.parent_id,
                        parses_standalone=ch.metadata.parses_standalone,
                        entity_ids=[ch.entity_id],
                        retrieval_reasons=[f"Parent header context for `{cand.chunk_id}`"],
                        min_hop_distance=cand.min_hop_distance,
                        is_seed_chunk=cand.is_seed_chunk,
                        is_primary_chunk=True,
                        relevance_score=round(cand.final_score * 0.9, 4),
                    )
                )
        return out

    def _assess_confidence_and_limitations(
        self,
        *,
        plan: HybridQueryPlan,
        selected_candidates: Sequence[FusedChunkCandidate],
        graph_result: GraphRetrievalResult,
        expansion_result: GraphExpansionResult,
        uncertain_rels: Sequence[ClassifiedGraphEdge],
        missing_chunks: Sequence[str],
        stale_refs: Sequence[str],
    ) -> Tuple[str, List[str]]:
        limitations: List[str] = []
        if plan.graph_plan:
            # Carry over non-obsolete warnings from graph_plan
            for w in plan.graph_plan.warnings:
                if "disabled in this graph-only engine" not in w:
                    limitations.append(w)

        if graph_result.errors:
            limitations.extend(graph_result.errors)
        if graph_result.unresolved_targets:
            limitations.append(
                f"Target symbol(s) could not be resolved in the Neo4j code graph: {', '.join(graph_result.unresolved_targets)}."
            )
        if graph_result.ambiguous_candidates:
            limitations.append(
                f"Symbol '{plan.spec.target_symbol}' matched {len(graph_result.ambiguous_candidates)} definitions; "
                "specify a qualified name or file path to disambiguate."
            )
        if expansion_result.truncated_by_limit:
            limitations.append(
                f"Post-retrieval graph expansion was capped at configured limits "
                f"(max_total_expanded_nodes={self.config.expansion.max_total_expanded_nodes}, "
                f"max_neighbors_per_seed={self.config.expansion.max_neighbors_per_seed})."
            )
        if uncertain_rels:
            limitations.append(
                f"{len(uncertain_rels)} relationship(s) involve external/unresolved symbols or ambiguous "
                "multi-target calls and are labeled [UNCERTAIN]."
            )
        if missing_chunks:
            limitations.append(
                f"{len(missing_chunks)} chunk ID(s) referenced in the index were missing from source storage and skipped."
            )
        if stale_refs:
            limitations.append(
                f"{len(stale_refs)} chunk(s) had stale disk content hashes or missing files and were excluded/flagged."
            )

        if not selected_candidates and not graph_result.edges and not graph_result.modules:
            limitations.append(
                "No relevant source-code chunks or graph entities matched the query across any enabled retriever."
            )
            return "empty", limitations

        if selected_candidates and all(c.is_low_confidence for c in selected_candidates):
            limitations.append(
                "All retrieved candidate chunks have weak lexical and semantic similarity scores; "
                "treat the returned snippets with caution."
            )
            return "weak", limitations

        # Check for conflicting top results between keyword and vector retrieval when no graph anchor exists
        if (
            not plan.has_symbol_anchor
            and plan.use_keyword_retrieval
            and plan.use_vector_retrieval
            and len(selected_candidates) >= 2
        ):
            kw_top = [c.chunk_id for c in selected_candidates if c.ranks_by_source.get("keyword") == 1]
            vec_top = [c.chunk_id for c in selected_candidates if c.ranks_by_source.get("vector") == 1]
            if kw_top and vec_top and kw_top[0] != vec_top[0]:
                overlap_any = any(
                    "keyword" in c.retrieval_sources and "vector" in c.retrieval_sources
                    for c in selected_candidates[:3]
                )
                if not overlap_any:
                    limitations.append(
                        "Keyword (BM25F) and semantic vector retrievers returned disjoint top candidates; "
                        "both perspectives are included via Reciprocal Rank Fusion."
                    )
                    return "moderate", limitations

        if plan.conservative_mode:
            limitations.append(
                "Query was broad or ambiguous; applied conservative retrieval plan without speculative graph expansion."
            )
            return "moderate", limitations

        return "high", limitations
