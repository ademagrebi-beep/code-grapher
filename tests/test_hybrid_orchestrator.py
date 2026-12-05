"""Comprehensive unit and integration test suite for Phase 6: Hybrid Retrieval Orchestrator."""
from __future__ import annotations

import os
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence

import _bootstrap  # noqa: F401
from code_indexer import (
    AllowedRelationshipType,
    AnswerGenerator,
    Chunk,
    ChunkerConfig,
    CodeRetrievalResult,
    CodeRetriever,
    DiscoveryConfig,
    FusionConfig,
    GraphEdgeHit,
    GraphEntityHit,
    GraphExpansionConfig,
    GraphRetrievalResult,
    InMemoryGraphDB,
    KeywordRetrievalResult,
    KeywordRetriever,
    KeywordSearchHit,
    Neo4jConfig,
    Neo4jIngestor,
    QueryContext,
    QueryIntent,
    QuerySpec,
    RetrievedCodeSnippet,
    TraversalDirection,
    VectorRetrievalResult,
    VectorRetriever,
    VectorSearchHit,
    chunk_source,
    index_repository,
)
from code_indexer.hybrid_orchestrator import (
    ClassifiedGraphEdge,
    DEFAULT_RRF_K,
    FusedChunkCandidate,
    GraphContextExpander,
    HybridOrchestratorConfig,
    HybridQueryContext,
    HybridQueryPlan,
    HybridQueryPlanner,
    HybridRetrievalOrchestrator,
    IntentAwareReranker,
    ReciprocalRankFusion,
    RelationshipConfidence,
    SelectionConfig,
    SubIntent,
)


# ── Mock Retrievers & Mock LLM for Deterministic Unit Tests ──────────────────

class CountingLLMProvider:
    """Mock LLM provider that tracks whether an LLM call was made."""

    def __init__(self, response: Dict[str, object]) -> None:
        self.response = response
        self.call_count = 0

    def parse_question(self, question: str, schema: Dict[str, object]) -> Dict[str, object]:
        self.call_count += 1
        return dict(self.response)


class SpyKeywordRetriever:
    """Mock KeywordRetriever recording invocations and returning deterministic hits."""

    def __init__(self, hits: List[KeywordSearchHit]) -> None:
        self.hits = hits
        self.call_count = 0

    def search(
        self,
        query: str,
        limit: Optional[int] = None,
        *,
        language: Optional[str] = None,
        file_constraint: Optional[str] = None,
        chunk_types: Optional[Sequence[str]] = None,
        min_score: float = 0.0,
    ) -> KeywordRetrievalResult:
        self.call_count += 1
        k = limit or 10
        return KeywordRetrievalResult(
            query=query,
            normalized_terms=query.lower().split(),
            hits=self.hits[:k],
            total_chunks_indexed=len(self.hits),
            total_candidates_scored=len(self.hits),
            retrieval_time_ms=0.5,
        )


class SpyVectorRetriever:
    """Mock VectorRetriever recording invocations and returning deterministic hits."""

    def __init__(self, hits: List[VectorSearchHit], missing_ids: Optional[List[str]] = None) -> None:
        self.hits = hits
        self.missing_ids = list(missing_ids or [])
        self.call_count = 0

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
        self.call_count += 1
        k = limit or top_k or 10
        return VectorRetrievalResult(
            query=query,
            model_name="mock-embedder",
            dimensions=384,
            hits=self.hits[:k],
            missing_chunk_ids=list(self.missing_ids),
            total_chunks_indexed=len(self.hits),
            retrieval_time_ms=0.6,
        )


class SpyAnswerGenerator:
    """Mock AnswerGenerator verifying seamless compatibility with HybridQueryContext."""

    def __init__(self) -> None:
        self.received_contexts: List[QueryContext] = []

    def generate_answer(self, context: QueryContext) -> str:
        self.received_contexts.append(context)
        top_id = context.snippets[0].chunk_id if context.snippets else "none"
        return f"Generated answer using {len(context.snippets)} snippets (top={top_id})"


# ── Multilingual Fixture Repository for End-to-End Integration Tests ─────────

_HYBRID_REPO_FILES: Dict[str, str] = {
    "src/auth/jwt_verifier.py": """import hmac
import hashlib

class TokenExpiredError(Exception):
    pass

def verify_jwt_signature(raw_token: str, secret_key: str) -> bool:
    \"\"\"Verify HMAC-SHA256 cryptographic signature on a bearer JWT session token.\"\"\"
    parts = raw_token.split(".")
    if len(parts) != 3:
        return False
    expected = hmac.new(secret_key.encode(), parts[0].encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, parts[2])

def authenticate_request(header_value: str, secret_key: str) -> bool:
    \"\"\"Validate incoming HTTP Authorization header and verify JWT token.\"\"\"
    if not header_value.startswith("Bearer "):
        return False
    token = header_value[7:].strip()
    return verify_jwt_signature(token, secret_key)
""",
    "src/net/retry_policy.ts": """export interface BackoffConfig {
    baseDelayMs: number;
    maxAttempts: number;
}

/**
 * Computes exponential backoff wait duration with jitter for transient network failures.
 */
export function computeExponentialBackoff(attempt: number, cfg: BackoffConfig): number {
    const exponential = cfg.baseDelayMs * Math.pow(2, attempt);
    return Math.min(exponential, 30000);
}

/**
 * Executes an RPC operation with automatic retry and exponential backoff delay.
 */
export async function executeWithRetry(op: () => Promise<string>, cfg: BackoffConfig): Promise<string> {
    const waitMs = computeExponentialBackoff(1, cfg);
    if (waitMs < 0) {
        throw new Error("invalid delay");
    }
    return await op();
}
""",
    "src/cache/lru_store.go": """package cache

// LRUCache evicts the least-recently-used in-memory entry when capacity is exceeded.
type LRUCache struct {
    capacity int
}

// EvictOldest removes the stalest cached key from memory to free space.
func (c *LRUCache) EvictOldest() bool {
    return c.capacity > 0
}

// PutItem inserts a key-value pair into the cache and triggers eviction if full.
func (c *LRUCache) PutItem(key string, value string) bool {
    if c.capacity <= 0 {
        c.EvictOldest()
    }
    return true
}
""",
    "src/billing/processor.py": """from src.auth.jwt_verifier import authenticate_request

class BaseProcessor:
    def validate(self, payload: dict) -> bool:
        return bool(payload)

class StripeProcessor(BaseProcessor):
    def validate(self, payload: dict) -> bool:
        return "amount_cents" in payload

    def charge_customer(self, token: str, payload: dict) -> bool:
        \"\"\"Authenticate session and charge customer credit card for order checkout.\"\"\"
        if not authenticate_request(token, "prod-secret"):
            return False
        return self.validate(payload)
""",
    "src/orders/validator.py": """class OrderValidator:
    def validate(self, payload: dict) -> bool:
        \"\"\"Ambiguous validate method with the same short name in another module.\"\"\"
        return "order_id" in payload

def dispatch_dynamic(handler, payload: dict) -> bool:
    \"\"\"Calls handler.validate dynamically where static type is unknown.\"\"\"
    return validate(payload)
""",
}


class HybridOrchestratorTest(unittest.TestCase):
    """Tests all 11 required hybrid retrieval orchestration scenarios."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls.repo_root = cls._tmp_dir.name
        for rel, content in _HYBRID_REPO_FILES.items():
            full = os.path.join(cls.repo_root, *rel.split("/"))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as fh:
                fh.write(content)

        cls.repo_index = index_repository(
            cls.repo_root,
            DiscoveryConfig(source_roots=("src",)),
            ChunkerConfig(max_chunk_size=2000, split_classes_into_methods=True),
        )
        cls.ingestor = Neo4jIngestor.in_memory(Neo4jConfig(repo_name="hybrid_test_repo"))
        cls.ingestor.ingest(cls.repo_index, incremental=True)
        cls.memory_db = cls.ingestor.memory_db
        cls.orchestrator = HybridRetrievalOrchestrator(
            memory_db=cls.memory_db,
            repository_index=cls.repo_index,
            repo_root=cls.repo_root,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp_dir.cleanup()

    # ── 1. Queries with Exact Symbol Anchors (Deterministic, Zero LLM Call) ──

    def test_01_exact_symbol_anchor_and_function_explanation(self) -> None:
        """Exact symbol lookup skips LLM & vector overhead; function explanation supplements with callees & lexical/vector."""
        counting_llm = CountingLLMProvider({"intent": "symbol_lookup", "target_symbol": "verify_jwt_signature"})
        planner = HybridQueryPlanner(
            llm_provider=counting_llm,
            known_symbols=[e.name for e in self.repo_index.entities],
            known_files=[m.file_path for m in self.repo_index.modules],
        )

        # Case A: Simple exact-symbol lookup -> deterministic, NO LLM call, NO unnecessary vector search
        plan_lookup = planner.plan("Show definition of `verify_jwt_signature`")
        self.assertEqual(counting_llm.call_count, 0, "LLM must not be called for deterministic exact-symbol query")
        self.assertTrue(plan_lookup.has_symbol_anchor)
        self.assertEqual(plan_lookup.sub_intent, SubIntent.EXACT_SYMBOL_LOOKUP)
        self.assertTrue(plan_lookup.use_graph_retrieval)
        self.assertFalse(plan_lookup.use_vector_retrieval)

        ctx_lookup = self.orchestrator.retrieve("Show definition of `verify_jwt_signature`")
        self.assertTrue(any("verify_jwt_signature" in (s.qualified_name or "") for s in ctx_lookup.snippets))
        self.assertEqual(ctx_lookup.metrics.vector_hits_count, 0)

        # Case B: Explaining a specific function -> resolves symbol, expands callees, and runs keyword + vector
        plan_explain = planner.plan("Explain how `authenticate_request` validates bearer tokens")
        self.assertEqual(counting_llm.call_count, 0)
        self.assertEqual(plan_explain.sub_intent, SubIntent.EXPLAIN_FUNCTION)
        self.assertTrue(plan_explain.use_graph_retrieval)
        self.assertTrue(plan_explain.use_keyword_retrieval)
        self.assertTrue(plan_explain.use_vector_retrieval)
        self.assertTrue(plan_explain.perform_graph_expansion)

        ctx_explain = self.orchestrator.retrieve("Explain how `authenticate_request` validates bearer tokens")
        qnames = {s.qualified_name for s in ctx_explain.snippets}
        self.assertIn("auth.jwt_verifier.authenticate_request", qnames)
        # Direct callee `verify_jwt_signature` should also be included as supporting dependency evidence
        self.assertIn("auth.jwt_verifier.verify_jwt_signature", qnames)

    # ── 2. Conceptual Queries Without Known Symbol Names ─────────────────────

    def test_02_conceptual_query_without_symbol_anchors_expands_graph(self) -> None:
        """Conceptual behavior queries run keyword + vector, fuse via RRF, and expand callers/callees in graph."""
        q = "Where is exponential backoff delay with retry implemented for transient network failures?"
        ctx = self.orchestrator.retrieve(q)
        self.assertIsNotNone(ctx.hybrid_plan)
        assert ctx.hybrid_plan is not None
        self.assertFalse(ctx.hybrid_plan.has_symbol_anchor)
        self.assertEqual(ctx.hybrid_plan.sub_intent, SubIntent.BEHAVIOR_IMPLEMENTATION)
        self.assertTrue(ctx.hybrid_plan.use_keyword_retrieval)
        self.assertTrue(ctx.hybrid_plan.use_vector_retrieval)
        self.assertTrue(ctx.hybrid_plan.perform_graph_expansion)

        retrieved_qnames = [s.qualified_name or "" for s in ctx.snippets]
        self.assertTrue(
            any("computeExponentialBackoff" in qn or "executeWithRetry" in qn for qn in retrieved_qnames),
            f"Expected backoff/retry functions in top snippets, got {retrieved_qnames}",
        )
        # Verify graph entities and CALLS relationship between executeWithRetry and computeExponentialBackoff were linked
        self.assertTrue(
            any(
                e.rel_type == "CALLS" and "computeExponentialBackoff" in e.target_name
                for e in ctx.graph_edges
            ),
            "Expected post-retrieval graph expansion to link CALLS edge to computeExponentialBackoff",
        )

    # ── 3. Graph-Only Structural Questions ───────────────────────────────────

    def test_03_graph_only_structural_questions_skip_keyword_and_vector(self) -> None:
        """Pure structural questions (callers, callees, inheritance) do not invoke keyword or vector retrievers."""
        spy_kw = SpyKeywordRetriever([])
        spy_vec = SpyVectorRetriever([])
        orch = HybridRetrievalOrchestrator(
            memory_db=self.memory_db,
            repository_index=self.repo_index,
            keyword_retriever=spy_kw,  # type: ignore[arg-type]
            vector_retriever=spy_vec,  # type: ignore[arg-type]
        )

        # Callers query
        ctx_callers = orch.retrieve("Which functions call `verify_jwt_signature`?")
        self.assertEqual(spy_kw.call_count, 0, "Keyword retriever should not run on pure callers query")
        self.assertEqual(spy_vec.call_count, 0, "Vector retriever should not run on pure callers query")
        caller_names = {e.source_name for e in ctx_callers.graph_edges if e.rel_type == "CALLS"}
        self.assertIn("auth.jwt_verifier.authenticate_request", caller_names)

        # Inheritance query
        ctx_inh = orch.retrieve("Which classes inherit from `BaseProcessor`?")
        self.assertEqual(spy_kw.call_count, 0)
        self.assertEqual(spy_vec.call_count, 0)
        sub_names = {e.source_name for e in ctx_inh.graph_edges if e.rel_type == "INHERITS"}
        self.assertIn("billing.processor.StripeProcessor", sub_names)

    # ── 4. Keyword and Vector Result Fusion (RRF Math & Scale Independence) ──

    def test_04_reciprocal_rank_fusion_math_and_scale_independence(self) -> None:
        """RRF combines uncalibrated BM25 and cosine scores strictly via 1/(k + rank) without adding raw scores."""
        fusion = ReciprocalRankFusion(FusionConfig(rrf_k=60))

        # Suppose KeywordRetriever gives chunk_A an extreme raw BM25 score of 999.0 at rank 1,
        # and chunk_B a modest score of 12.0 at rank 2.
        # VectorRetriever gives chunk_B rank 1 (cosine 0.91) and chunk_C rank 2 (cosine 0.85).
        # Under RRF(k=60):
        # - chunk_B appears in both at rank 2 and rank 1 -> 1/(60+2) + 1/(60+1) = 1/62 + 1/61 = 0.03252248
        # - chunk_A appears only in keyword at rank 1 -> 1/(60+1) = 1/61 = 0.01639344
        # If raw scores were naively summed, chunk_A (999.0) would crush chunk_B (12.91).
        # With RRF, chunk_B outranks chunk_A!
        kw_hits = [
            KeywordSearchHit(
                chunk_id="file.py::funcA@whole",
                file_path="file.py",
                language="python",
                symbol_name="funcA",
                qualified_name="pkg.funcA",
                entity_id="file.py::funcA",
                entity_kind="function",
                chunk_type="function",
                strategy="complete_entity",
                start_line=1,
                end_line=5,
                signature="def funcA()",
                text="def funcA():\n    return 1\n",
                context_header="# funcA",
                parent_chunk_id=None,
                parses_standalone=True,
                score=999.0,
                explanation="exact token",
            ),
            KeywordSearchHit(
                chunk_id="file.py::funcB@whole",
                file_path="file.py",
                language="python",
                symbol_name="funcB",
                qualified_name="pkg.funcB",
                entity_id="file.py::funcB",
                entity_kind="function",
                chunk_type="function",
                strategy="complete_entity",
                start_line=10,
                end_line=15,
                signature="def funcB()",
                text="def funcB():\n    return 2\n",
                context_header="# funcB",
                parent_chunk_id=None,
                parses_standalone=True,
                score=12.0,
                explanation="bm25 match",
            ),
        ]
        vec_hits = [
            VectorSearchHit(
                chunk_id="file.py::funcB@whole",
                file_path="file.py",
                language="python",
                symbol_name="funcB",
                qualified_name="pkg.funcB",
                entity_id="file.py::funcB",
                entity_kind="function",
                chunk_type="function",
                strategy="complete_entity",
                start_line=10,
                end_line=15,
                signature="def funcB()",
                text="def funcB():\n    return 2\n",
                context_header="# funcB",
                parent_chunk_id=None,
                parses_standalone=True,
                similarity_score=0.91,
                model_name="mock",
            ),
            VectorSearchHit(
                chunk_id="file.py::funcC@whole",
                file_path="file.py",
                language="python",
                symbol_name="funcC",
                qualified_name="pkg.funcC",
                entity_id="file.py::funcC",
                entity_kind="function",
                chunk_type="function",
                strategy="complete_entity",
                start_line=20,
                end_line=25,
                signature="def funcC()",
                text="def funcC():\n    return 3\n",
                context_header="# funcC",
                parent_chunk_id=None,
                parses_standalone=True,
                similarity_score=0.85,
                model_name="mock",
            ),
        ]

        fused = fusion.fuse(keyword_hits=kw_hits, vector_hits=vec_hits)
        self.assertEqual(len(fused), 3)
        self.assertEqual(fused[0].chunk_id, "file.py::funcB@whole")
        expected_b_rrf = (1.0 / (60.0 + 2.0)) + (1.0 / (60.0 + 1.0))
        expected_a_rrf = 1.0 / (60.0 + 1.0)
        self.assertAlmostEqual(fused[0].rrf_score, expected_b_rrf, places=7)
        self.assertAlmostEqual(fused[1].rrf_score, expected_a_rrf, places=7)

    # ── 5. Duplicate Chunk IDs Across Retrievers ─────────────────────────────

    def test_05_duplicate_chunk_ids_deduplicated_with_full_provenance(self) -> None:
        """A chunk returned by graph, keyword, and vector is emitted once with all contributing ranks and scores preserved."""
        cid = "src/auth/jwt_verifier.py::verify_jwt_signature@whole"
        ch = self.repo_index.chunk_map()[cid]
        g_snip = RetrievedCodeSnippet(
            chunk_id=cid,
            file_path=ch.file_path,
            language="python",
            chunk_type="function",
            strategy="complete_entity",
            start_line=ch.start_line,
            end_line=ch.end_line,
            text=ch.text,
            context_header=ch.context_header,
            qualified_name=ch.qualified_name,
            signature=ch.metadata.signature,
            entity_ids=[ch.entity_id],
            retrieval_reasons=["Direct graph seed"],
            min_hop_distance=0,
            is_seed_chunk=True,
            is_primary_chunk=True,
        )
        kw_hit = KeywordSearchHit(
            chunk_id=cid,
            file_path=ch.file_path,
            language="python",
            symbol_name="verify_jwt_signature",
            qualified_name=ch.qualified_name,
            entity_id=ch.entity_id,
            entity_kind="function",
            chunk_type="function",
            strategy="complete_entity",
            start_line=ch.start_line,
            end_line=ch.end_line,
            signature=ch.metadata.signature,
            text=ch.text,
            context_header=ch.context_header,
            parent_chunk_id=None,
            parses_standalone=True,
            score=42.5,
            explanation="exact symbol match",
        )
        vec_hit = VectorSearchHit(
            chunk_id=cid,
            file_path=ch.file_path,
            language="python",
            symbol_name="verify_jwt_signature",
            qualified_name=ch.qualified_name,
            entity_id=ch.entity_id,
            entity_kind="function",
            chunk_type="function",
            strategy="complete_entity",
            start_line=ch.start_line,
            end_line=ch.end_line,
            signature=ch.metadata.signature,
            text=ch.text,
            context_header=ch.context_header,
            parent_chunk_id=None,
            parses_standalone=True,
            similarity_score=0.88,
            model_name="mock",
        )

        fused = self.orchestrator.fusion.fuse(
            graph_snippets=[g_snip],
            keyword_hits=[kw_hit],
            vector_hits=[vec_hit],
        )
        self.assertEqual(len(fused), 1)
        cand = fused[0]
        self.assertEqual(cand.retrieval_sources, ["graph", "keyword", "vector"])
        self.assertEqual(cand.ranks_by_source, {"graph": 1, "keyword": 1, "vector": 1})
        self.assertAlmostEqual(cand.raw_scores_by_source["keyword"], 42.5)
        self.assertAlmostEqual(cand.raw_scores_by_source["vector"], 0.88)
        self.assertEqual(cand.origin_label, "multiple(graph+keyword+vector)")

    # ── 6. Missing Chunks and Stale Index Entries ────────────────────────────

    def test_06_missing_chunks_and_stale_entries_handled_gracefully(self) -> None:
        """Missing chunk IDs and modified disk files are reported in context without fabricating source code."""
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "mod.py")
            with open(fp, "w", encoding="utf-8") as fh:
                fh.write("def compute_tax(amount: float) -> float:\n    return amount * 0.2\n")
            idx = index_repository(tmp)
            ing = Neo4jIngestor.in_memory()
            ing.ingest(idx)

            # Corrupt/modify the file on disk after indexing so the slice hash is stale
            with open(fp, "w", encoding="utf-8") as fh:
                fh.write("def compute_tax(amount: float) -> float:\n    return amount * 0.99999\n")

            # Also inject a ghost missing chunk ID from mock vector retriever
            spy_vec = SpyVectorRetriever(hits=[], missing_ids=["mod.py::ghost_fn@whole"])
            orch = HybridRetrievalOrchestrator(
                memory_db=ing.memory_db,
                repository_index=idx,
                repo_root=tmp,
                vector_retriever=spy_vec,  # type: ignore[arg-type]
            )
            ctx = orch.retrieve("Explain how `compute_tax` calculates tax")
            self.assertIn("mod.py::ghost_fn@whole", ctx.missing_chunks)
            self.assertTrue(
                any("compute_tax" in s for s in ctx.stale_references),
                f"Expected stale reference warning for modified disk file, got {ctx.stale_references}",
            )

    # ── 7. Queries with Weak or Conflicting Retrieval Results ────────────────

    def test_07_weak_or_conflicting_results_and_broad_queries(self) -> None:
        """Weak multi-retriever hits are flagged as low-confidence (not proof), and broad queries use conservative mode."""
        # Case A: Both keyword and vector return weak, low-score hits on the same chunk
        weak_cid = "src/cache/lru_store.go::LRUCache.EvictOldest@whole"
        ch = self.repo_index.chunk_map()[weak_cid]
        weak_kw = SpyKeywordRetriever([
            KeywordSearchHit(
                chunk_id=weak_cid,
                file_path=ch.file_path,
                language="go",
                symbol_name="EvictOldest",
                qualified_name=ch.qualified_name,
                entity_id=ch.entity_id,
                entity_kind="method",
                chunk_type="method",
                strategy="complete_entity",
                start_line=ch.start_line,
                end_line=ch.end_line,
                signature=ch.metadata.signature,
                text=ch.text,
                context_header=ch.context_header,
                parent_chunk_id=None,
                parses_standalone=True,
                score=0.5,  # Below min_keyword_score_for_confidence (4.0)
                explanation="weak incidental token",
            )
        ])
        weak_vec = SpyVectorRetriever([
            VectorSearchHit(
                chunk_id=weak_cid,
                file_path=ch.file_path,
                language="go",
                symbol_name="EvictOldest",
                qualified_name=ch.qualified_name,
                entity_id=ch.entity_id,
                entity_kind="method",
                chunk_type="method",
                strategy="complete_entity",
                start_line=ch.start_line,
                end_line=ch.end_line,
                signature=ch.metadata.signature,
                text=ch.text,
                context_header=ch.context_header,
                parent_chunk_id=None,
                parses_standalone=True,
                similarity_score=0.04,  # Below min_vector_cosine_for_confidence (0.18)
                model_name="mock",
            )
        ])
        orch = HybridRetrievalOrchestrator(
            memory_db=self.memory_db,
            repository_index=self.repo_index,
            keyword_retriever=weak_kw,  # type: ignore[arg-type]
            vector_retriever=weak_vec,  # type: ignore[arg-type]
        )
        ctx_weak = orch.retrieve("quantum entanglement tensor hologram")
        # Even though BOTH keyword and vector returned weak_cid at rank #1, it must be marked weak!
        self.assertEqual(ctx_weak.retrieval_confidence, "weak")
        self.assertTrue(ctx_weak.fused_candidates[0].is_low_confidence)
        self.assertIn("Retrieval Confidence Warning (`weak`)", ctx_weak.format_for_llm())

        # Case B: Broad / ambiguous query triggers conservative mode without graph expansion
        ctx_broad = self.orchestrator.retrieve("help")
        assert ctx_broad.hybrid_plan is not None
        self.assertTrue(ctx_broad.hybrid_plan.conservative_mode)
        self.assertFalse(ctx_broad.hybrid_plan.perform_graph_expansion)

    # ── 8. Graph Expansion Limits ────────────────────────────────────────────

    def test_08_graph_expansion_limits_enforced(self) -> None:
        """Graph expansion respects max_seed_entities, max_neighbors_per_seed, and max_total_expanded_nodes."""
        tight_cfg = HybridOrchestratorConfig(
            expansion=GraphExpansionConfig(
                max_seed_entities=1,
                max_neighbors_per_seed=1,
                max_total_expanded_nodes=1,
                max_expansion_depth=1,
            )
        )
        orch = HybridRetrievalOrchestrator(
            memory_db=self.memory_db,
            repository_index=self.repo_index,
            config=tight_cfg,
        )
        ctx = orch.retrieve("How does customer credit card checkout authentication and validation work?")
        self.assertIsInstance(ctx.metrics, object)
        self.assertLessEqual(ctx.metrics.graph_Expansion_nodes_added, 1)  # type: ignore[attr-defined]

    # ── 9. Confirmed Versus Uncertain Relationships ──────────────────────────

    def test_09_confirmed_versus_uncertain_relationships(self) -> None:
        """Resolved single-target internal edges are CONFIRMED; external or ambiguous multi-target calls are UNCERTAIN."""
        # 1. `verify_jwt_signature` calls external `hmac.new` / `hmac.compare_digest` -> UNCERTAIN
        #    and is called by internal `authenticate_request` -> CONFIRMED
        ctx_jwt = self.orchestrator.retrieve("What functions does `verify_jwt_signature` call?")
        self.assertTrue(
            len(ctx_jwt.uncertain_relationships) >= 1,
            "External library calls (hmac.*) must be classified as UNCERTAIN",
        )
        for ue in ctx_jwt.uncertain_relationships:
            self.assertEqual(ue.confidence, RelationshipConfidence.UNCERTAIN)
            self.assertIn("[UNCERTAIN", ue.format_readable())

        ctx_auth = self.orchestrator.retrieve("What functions does `authenticate_request` call?")
        confirmed_targets = {ce.edge.target_name for ce in ctx_auth.confirmed_relationships}
        self.assertIn("auth.jwt_verifier.verify_jwt_signature", confirmed_targets)

        # 2. `dispatch_dynamic` calls `validate(payload)` which matches 3 `validate` methods across the repo -> UNCERTAIN
        ctx_dyn = self.orchestrator.retrieve("What functions does `dispatch_dynamic` call?")
        self.assertTrue(
            any(
                ue.edge.rel_type == "CALLS" and "validate" in ue.edge.target_name
                for ue in ctx_dyn.uncertain_relationships
            ),
            f"Ambiguous multi-target call to 'validate' must be UNCERTAIN, got confirmed={ctx_dyn.confirmed_relationships}",
        )
        llm_prompt = ctx_dyn.format_for_llm()
        self.assertIn("Uncertain / Unverified Relationships", llm_prompt)

    # ── 10. Context-Budget Enforcement ───────────────────────────────────────

    def test_10_context_budget_enforcement_and_diversity(self) -> None:
        """Selection enforces both max_context_chars / max_context_tokens and max_chunks while recording truncated IDs."""
        small_budget_cfg = HybridOrchestratorConfig(
            selection=SelectionConfig(
                max_chunks=2,
                max_context_chars=450,
                max_context_tokens=110,
            )
        )
        orch = HybridRetrievalOrchestrator(
            memory_db=self.memory_db,
            repository_index=self.repo_index,
            config=small_budget_cfg,
        )
        ctx = orch.retrieve("How does the system handle authentication, retries, caching, and billing?")
        self.assertLessEqual(len(ctx.snippets), 2)
        total_chars = sum(len(s.text) for s in ctx.snippets)
        self.assertLessEqual(total_chars, 450)
        self.assertGreater(len(ctx.truncated_chunk_ids), 0)

    # ── 11. Provenance, Source-Code Correctness & AnswerGenerator Integration ─

    def test_11_provenance_source_correctness_and_answer_generator(self) -> None:
        """Every snippet matches exact repository lines, carries origin provenance, and works with AnswerGenerator."""
        spy_ans = SpyAnswerGenerator()
        orch = HybridRetrievalOrchestrator(
            memory_db=self.memory_db,
            repository_index=self.repo_index,
            repo_root=self.repo_root,
            answer_generator=spy_ans,
        )
        result = orch.query("How does `charge_customer` authenticate and charge a customer?")
        ctx: HybridQueryContext = result["context"]
        self.assertIsNotNone(result["answer"])
        self.assertEqual(len(spy_ans.received_contexts), 1)
        self.assertGreater(len(ctx.snippets), 0)

        canonical_map = self.repo_index.chunk_map()
        for snip in ctx.snippets:
            self.assertIn(snip.chunk_id, canonical_map)
            orig_chunk = canonical_map[snip.chunk_id]
            self.assertEqual(snip.text, orig_chunk.text)
            self.assertEqual(snip.file_path, orig_chunk.file_path)
            self.assertEqual(snip.start_line, orig_chunk.start_line)
            self.assertEqual(snip.end_line, orig_chunk.end_line)
            self.assertIn(snip.chunk_id, ctx.candidate_provenance)
            prov = ctx.candidate_provenance[snip.chunk_id]
            self.assertTrue(prov["origin_label"])

        # Architecture overview test
        ctx_arch = orch.retrieve("Give me a high-level architecture overview of the repository")
        assert ctx_arch.hybrid_plan is not None
        self.assertEqual(ctx_arch.hybrid_plan.sub_intent, SubIntent.BROAD_ARCHITECTURE)
        self.assertGreaterEqual(len(ctx_arch.modules), 4)


if __name__ == "__main__":
    unittest.main()
