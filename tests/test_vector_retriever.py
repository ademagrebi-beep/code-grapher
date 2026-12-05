import _bootstrap  # noqa: F401

import math
import os
import tempfile
import unittest

from code_indexer import (
    CallableEmbeddingModel,
    OllamaEmbeddingModel,
    ChunkerConfig,
    DiscoveryConfig,
    EmbeddingInputConfig,
    Neo4jConfig,
    Neo4jIngestor,
    PersistentVectorStore,
    PolyglotCodeSemanticEmbedder,
    RetrievedCodeSnippet,
    VectorRetriever,
    VectorRetrieverConfig,
    build_chunk_embedding_text,
    cosine_similarity,
    index_repository,
)


class VectorRetrieverTests(unittest.TestCase):
    """Comprehensive unit and integration tests for Phase 5 Vector-Based Semantic Retrieval."""

    POLYGLOT_FILES = {
        "src/auth/jwt_token.py": "\n".join([
            "import hmac",
            "import hashlib",
            "",
            "class JwtTokenValidator:",
            '    """Verifies HMAC-SHA256 bearer tokens and checks expiration timestamps."""',
            "",
            "    def verify_bearer_token(self, raw_token: str, secret_key: str) -> bool:",
            "        # Reject expired or malformed cryptographic signatures",
            "        expected = hmac.new(secret_key.encode(), raw_token.encode(), hashlib.sha256).hexdigest()",
            "        return len(expected) == 64",
        ]) + "\n",
        "src/billing/retry_policy.ts": "\n".join([
            "/**",
            " * Exponential backoff calculator with jitter for transient payment network failures.",
            " */",
            "export class ExponentialBackoffPolicy {",
            "    constructor(private readonly baseDelayMs: number = 250) {}",
            "",
            "    computeNextRetryDelay(attemptNumber: number): number {",
            "        // Multiply base delay by power of two and cap at thirty seconds",
            "        const backoff = this.baseDelayMs * Math.pow(2, attemptNumber);",
            "        return Math.min(backoff, 30000);",
            "    }",
            "}",
        ]) + "\n",
        "pkg/cache/lru_eviction.go": "\n".join([
            "package cache",
            "",
            "// LRUCache evicts the least recently accessed entries when memory capacity is exceeded.",
            "type LRUCache struct {",
            "    capacity int",
            "}",
            "",
            "func (c *LRUCache) EvictOldestEntry() bool {",
            "    // Remove stale key-value pair from doubly linked list",
            "    return c.capacity > 0",
            "}",
        ]) + "\n",
        "src/storage/wal_writer.rs": "\n".join([
            "/// Append-only write-ahead log (WAL) ensuring durability across crash recovery.",
            "pub struct WriteAheadLog {",
            "    pub flush_interval_ms: u64,",
            "}",
            "",
            "impl WriteAheadLog {",
            "    pub fn fsync_journal_segment(&self, segment_id: u64) -> bool {",
            "        // Flush dirty disk pages to non-volatile storage",
            "        segment_id > 0",
            "    }",
            "}",
        ]) + "\n",
        "src/payments/checkout_ledger.py": "\n".join([
            "class CheckoutLedger:",
            '    """Records customer invoice charges, currency balances, and refunds."""',
            "",
            "    def record_invoice_charge(self, order_id: str, amount_usd: int) -> dict:",
            '        return {"order_id": order_id, "charged_usd": amount_usd}',
        ]) + "\n",
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.repo_root = cls._tmpdir.name
        for rel, content in cls.POLYGLOT_FILES.items():
            full = os.path.join(cls.repo_root, *rel.split("/"))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as fh:
                fh.write(content)

        cls.index = index_repository(
            cls.repo_root,
            DiscoveryConfig(source_roots=("src",)),
            ChunkerConfig(max_chunk_size=4000, split_classes_into_methods=True),
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    # ── 1. Deterministic Document Embedding Input Construction ───────────────

    def test_01_deterministic_embedding_input_construction(self):
        chunk_map = self.index.chunk_map()
        entity_map = self.index.entity_map()
        target_chunk = chunk_map["src/auth/jwt_token.py::JwtTokenValidator.verify_bearer_token@whole"]
        target_entity = entity_map[target_chunk.entity_id]

        text1 = build_chunk_embedding_text(target_chunk, entity=target_entity)
        text2 = build_chunk_embedding_text(target_chunk, entity=target_entity)
        self.assertEqual(text1, text2)
        self.assertIn("Language: python | File: src/auth/jwt_token.py", text1)
        self.assertIn("Symbol (method): auth.jwt_token.JwtTokenValidator.verify_bearer_token", text1)
        self.assertIn("Signature: def verify_bearer_token(self, raw_token: str, secret_key: str) -> bool", text1)
        self.assertIn("Reject expired or malformed cryptographic signatures", text1)
        self.assertIn("Source Code:", text1)

        # Verify max_code_chars truncation is respected without mutating canonical chunk.text
        short_cfg = EmbeddingInputConfig(max_code_chars=45)
        truncated = build_chunk_embedding_text(target_chunk, entity=target_entity, config=short_cfg)
        self.assertLess(len(truncated), len(text1))
        self.assertIn("hashlib.sha256", target_chunk.text)  # Canonical chunk text untouched

    # ── 2. Embedding Generation & L2 Normalization ───────────────────────────

    def test_02_embedding_generation_and_l2_normalization(self):
        embedder = PolyglotCodeSemanticEmbedder(dimensions=384)
        vecs = embedder.embed_documents([
            "def verify_bearer_token(raw_token: str) -> bool: ...",
            "func (c *LRUCache) EvictOldestEntry() bool { ... }",
        ])
        self.assertEqual(len(vecs), 2)
        for v in vecs:
            self.assertEqual(len(v), 384)
            norm = math.sqrt(sum(x * x for x in v))
            self.assertAlmostEqual(norm, 1.0, places=5)

        q_vec = embedder.embed_query("How do we authenticate user credentials and validate tokens?")
        self.assertEqual(len(q_vec), 384)
        # Query about authentication/tokens must have much higher cosine similarity with JWT chunk than LRU cache
        sim_auth = cosine_similarity(q_vec, vecs[0])
        sim_cache = cosine_similarity(q_vec, vecs[1])
        self.assertGreater(sim_auth, sim_cache + 0.15)

    # ── 3. Persistence Across Restarts & Incremental Updates ─────────────────

    def test_03_persistence_across_restarts_and_incremental_reindex(self):
        with tempfile.TemporaryDirectory() as db_dir:
            db_file = os.path.join(db_dir, "vectors.sqlite3")

            # First session: index all repository chunks to SQLite file
            ret1 = VectorRetriever(repository_index=self.index, db_path=db_file)
            stats1 = ret1.last_index_stats
            self.assertIsNotNone(stats1)
            self.assertEqual(stats1.chunks_added, len(self.index.chunks))
            self.assertEqual(stats1.chunks_skipped_unchanged, 0)
            ret1.close()

            # Second session (simulated application restart): re-open same SQLite file
            ret2 = VectorRetriever(repository_index=self.index, db_path=db_file)
            stats2 = ret2.last_index_stats
            self.assertIsNotNone(stats2)
            # All chunks must be skipped as unchanged (0 re-embedded)
            self.assertEqual(stats2.chunks_added, 0)
            self.assertEqual(stats2.chunks_updated, 0)
            self.assertEqual(stats2.chunks_skipped_unchanged, len(self.index.chunks))

            # Verify search works from persisted SQLite vectors
            res = ret2.search("in-memory memoization and cache eviction", top_k=3)
            self.assertGreaterEqual(len(res.hits), 1)
            self.assertEqual(res.hits[0].file_path, "pkg/cache/lru_eviction.go")

            # Incremental update: remove 1 file's chunks from the list and re-index
            subset_chunks = [c for c in self.index.chunks if c.file_path != "src/payments/checkout_ledger.py"]
            removed_count = len(self.index.chunks) - len(subset_chunks)
            stats3 = ret2.index_chunks(subset_chunks, entities=self.index.entities, modules=self.index.modules, incremental=True)
            self.assertEqual(stats3.chunks_pruned_deleted, removed_count)
            self.assertEqual(stats3.chunks_skipped_unchanged, len(subset_chunks))
            self.assertEqual(ret2.total_chunks, len(subset_chunks))
            ret2.close()

    # ── 4. Semantic Retrieval Ranking (Conceptual & Synonym Queries) ─────────

    def test_04_semantic_retrieval_ranking_on_synonym_and_conceptual_queries(self):
        retriever = VectorRetriever(repository_index=self.index)

        # Synonym query 1: uses 'memoization' and 'invalidation' (words NOT present in lru_eviction.go)
        res_cache = retriever.search("in-memory memoization and ttl invalidation when full", top_k=3)
        self.assertEqual(res_cache.hits[0].file_path, "pkg/cache/lru_eviction.go")

        # Synonym query 2: uses 'fault tolerance' and 'throttling wait time' (not literally in retry_policy.ts)
        res_retry = retriever.search("fault tolerance throttling wait time between failed attempts", top_k=3)
        self.assertEqual(res_retry.hits[0].file_path, "src/billing/retry_policy.ts")

        # Synonym query 3: uses 'checkpoint persistence after system crash'
        res_wal = retriever.search("checkpoint persistence and disk recovery after system crash", top_k=3)
        self.assertEqual(res_wal.hits[0].file_path, "src/storage/wal_writer.rs")

    # ── 5. Missing or Deleted Canonical Chunks Handled Gracefully ────────────

    def test_05_missing_or_deleted_canonical_chunks_handled_without_fabrication(self):
        retriever = VectorRetriever(repository_index=self.index)
        target_cid = "pkg/cache/lru_eviction.go::LRUCache.EvictOldestEntry@whole"

        # Simulate chunk disappearing from canonical source storage while its vector remains in SQLite
        retriever.chunk_map.pop(target_cid, None)
        retriever.repo_root = None

        res = retriever.search("remove stale key-value pair from doubly linked list", top_k=5)
        self.assertIn(target_cid, res.missing_chunk_ids)
        self.assertTrue(all(h.chunk_id != target_cid for h in res.hits))

        # Now attach repo_root so disk fallback resolves the canonical source lines and verifies content_hash
        retriever.attach_source_catalog(repo_root=self.repo_root)
        res_disk = retriever.search("remove stale key-value pair from doubly linked list", top_k=5)
        self.assertNotIn(target_cid, res_disk.missing_chunk_ids)
        self.assertEqual(res_disk.hits[0].chunk_id, target_cid)
        self.assertIn("EvictOldestEntry", res_disk.hits[0].text)

    # ── 6. Multilingual Code & Multilingual Natural-Language Queries ─────────

    def test_06_multilingual_code_and_non_english_queries(self):
        retriever = VectorRetriever(repository_index=self.index)

        # French query asking about user authentication and security token verification
        res_fr_auth = retriever.search("Comment vérifier le jeton d'authentification et la sécurité des identifiants?", top_k=3)
        self.assertEqual(res_fr_auth.hits[0].file_path, "src/auth/jwt_token.py")
        self.assertEqual(res_fr_auth.hits[0].language, "python")

        # French query asking about exponential retry delay on network failure
        res_fr_retry = retriever.search("Calculer le délai de temporisation exponentiel après une panne transitoire", top_k=3)
        self.assertEqual(res_fr_retry.hits[0].file_path, "src/billing/retry_policy.ts")
        self.assertEqual(res_fr_retry.hits[0].language, "typescript")

        # Spanish query asking about billing invoices and payment charges
        res_es_pay = retriever.search("¿Dónde se registran los pagos de facturas y el cobro de pedidos?", top_k=3)
        self.assertEqual(res_es_pay.hits[0].file_path, "src/payments/checkout_ledger.py")

        # Arabic query asking about authentication token security
        res_ar_auth = retriever.search("كيف يتم التحقق من مصادقة الرمز وأمان التوكن؟", top_k=3)
        self.assertEqual(res_ar_auth.hits[0].file_path, "src/auth/jwt_token.py")

    # ── 7. Canonical Chunk ID Resolution,Snippet Conversion & Custom Model ───

    def test_07_canonical_chunk_resolution_and_pluggable_embedding_model(self):
        retriever = VectorRetriever(repository_index=self.index)
        res = retriever.search("exponential backoff retry delay", top_k=3)
        hit = res.hits[0]
        canonical = self.index.chunk_map()[hit.chunk_id]

        self.assertEqual(hit.chunk_id, canonical.id)
        self.assertEqual(hit.file_path, canonical.file_path)
        self.assertEqual(hit.start_line, canonical.start_line)
        self.assertEqual(hit.end_line, canonical.end_line)
        self.assertEqual(hit.text, canonical.text)
        self.assertIs(hit.chunk, canonical)
        self.assertGreaterEqual(hit.similarity_score, -1.0)
        self.assertLessEqual(hit.similarity_score, 1.0)

        snippet = hit.to_code_snippet()
        self.assertIsInstance(snippet, RetrievedCodeSnippet)
        self.assertEqual(snippet.chunk_id, canonical.id)
        self.assertEqual(snippet.text, canonical.text)

        # Verify pluggable custom EmbeddingModel via CallableEmbeddingModel
        custom_model = CallableEmbeddingModel(
            embed_fn=lambda texts: [[float(len(t)), 1.0, 0.5, 0.25] for t in texts],
            name="test-4d-embedder",
            dims=4,
        )
        custom_ret = VectorRetriever(repository_index=self.index, embedding_model=custom_model)
        custom_res = custom_ret.search("any query", top_k=2)
        self.assertEqual(custom_res.model_name, "test-4d-embedder")
        self.assertEqual(custom_res.dimensions, 4)
        self.assertEqual(len(custom_res.hits), 2)

        # Verify indexing from InMemoryGraphDB
        ingestor = Neo4jIngestor.in_memory(Neo4jConfig(repo_name="vec_db_test"))
        ingestor.ingest(self.index)
        db_ret = VectorRetriever(memory_db=ingestor.memory_db)
        db_res = db_ret.search("write ahead log crash recovery", top_k=2)
        self.assertEqual(db_res.hits[0].file_path, "src/storage/wal_writer.rs")



    def test_08_local_ollama_embedding_model(self) -> None:
        """OllamaEmbeddingModel formats /api/embed requests and L2-normalizes returned vectors."""
        calls = []

        def fake_post(url, payload, timeout):
            calls.append((url, payload, timeout))
            inputs = payload["input"]
            return {
                "model": payload["model"],
                "embeddings": [[float(i + 1), 2.0, 3.0, 4.0] for i in range(len(inputs))],
            }

        emb = OllamaEmbeddingModel(
            model_name="nomic-embed-text",
            base_url="localhost:11434",
            dimensions=4,
            post_fn=fake_post,
        )
        self.assertEqual(emb.model_name, "ollama/nomic-embed-text")
        vecs = emb.embed_documents(["def foo(): pass", "class Bar: pass"])
        self.assertEqual(len(vecs), 2)
        self.assertAlmostEqual(sum(x * x for x in vecs[0]), 1.0, places=5)
        self.assertEqual(calls[0][0], "http://localhost:11434/api/embed")
        q_vec = emb.embed_query("how does foo work?")
        self.assertEqual(len(q_vec), 4)
        self.assertAlmostEqual(sum(x * x for x in q_vec), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
