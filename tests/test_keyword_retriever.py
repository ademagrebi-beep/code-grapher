import _bootstrap  # noqa: F401

import os
import tempfile
import textwrap
import unittest

from code_indexer import (
    ChunkerConfig,
    DiscoveryConfig,
    KeywordRetriever,
    KeywordRetrieverConfig,
    Neo4jConfig,
    Neo4jIngestor,
    RetrievedCodeSnippet,
    index_repository,
    split_identifier_subtokens,
    stem_token,
    tokenize_code_text,
)


def src_of(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


class KeywordRetrieverTests(unittest.TestCase):
    """Comprehensive unit and integration tests for Phase 4 Keyword-Based Lexical Retrieval."""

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
            "",
            "    def parse_claims(self, raw_token: str) -> dict:",
            '        return {"sub": raw_token}',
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
        "src/utils/noise_padding.py": "\n".join([
            "def generic_helper_one(x: int) -> int:",
            '    """A long function containing many common programming keywords and incidental words."""',
            "    if x > 0:",
            "        for i in range(10):",
            "            if i == x:",
            "                return i + 1",
            "    # Mention verify_bearer_token once in a long body to test field-aware ranking",
            '    note = "incidental body reference to verify_bearer_token in a generic utility"',
            "    return len(note)",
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
        cls.retriever = KeywordRetriever(repository_index=cls.index)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    # ── 1. Exact Symbol Lookup & Field-Aware Ranking ─────────────────────────

    def test_01_exact_symbol_lookup_outranks_incidental_body_mention(self):
        res = self.retriever.search("verify_bearer_token", limit=5)
        self.assertGreaterEqual(len(res.hits), 2)
        top_hit = res.hits[0]
        self.assertEqual(top_hit.chunk_id, "src/auth/jwt_token.py::JwtTokenValidator.verify_bearer_token@whole")
        self.assertEqual(top_hit.symbol_name, "verify_bearer_token")
        self.assertIn("symbol", top_hit.matched_fields)

        second_hit = next(h for h in res.hits if h.file_path == "src/utils/noise_padding.py")
        self.assertGreater(
            top_hit.score,
            second_hit.score * 2.0,
            f"Direct symbol match ({top_hit.score}) should strongly outrank incidental body match ({second_hit.score})",
        )

    # ── 2. Partial Identifier Matches (camelCase, PascalCase, snake_case) ────

    def test_02_partial_identifier_and_subtoken_matching(self):
        self.assertEqual(
            split_identifier_subtokens("computeNextRetryDelay"),
            ["compute", "next", "retry", "delay"],
        )
        self.assertEqual(
            split_identifier_subtokens("LRUCache"),
            ["lru", "cache"],
        )

        res_camel = self.retriever.search("RetryDelay", limit=5)
        self.assertGreaterEqual(len(res_camel.hits), 1)
        self.assertEqual(
            res_camel.hits[0].chunk_id,
            "src/billing/retry_policy.ts::ExponentialBackoffPolicy.computeNextRetryDelay@whole",
        )

        res_snake = self.retriever.search("fsync journal", limit=5)
        self.assertGreaterEqual(len(res_snake.hits), 1)
        self.assertEqual(
            res_snake.hits[0].chunk_id,
            "src/storage/wal_writer.rs::WriteAheadLog.fsync_journal_segment@whole",
        )

        res_prefix = self.retriever.search("EvictOldest", limit=5)
        self.assertEqual(
            res_prefix.hits[0].chunk_id,
            "pkg/cache/lru_eviction.go::LRUCache.EvictOldestEntry@whole",
        )

    # ── 3. Conceptual Natural-Language Queries With No Known Symbol ──────────

    def test_03_conceptual_queries_with_no_known_symbol(self):
        res_backoff = self.retriever.search(
            "How do we calculate exponential backoff with jitter for transient payment failures?",
            limit=5,
        )
        self.assertGreaterEqual(len(res_backoff.hits), 1)
        top_files = [h.file_path for h in res_backoff.hits[:2]]
        self.assertIn("src/billing/retry_policy.ts", top_files)

        res_wal = self.retriever.search(
            "Where is crash recovery durability and flushing dirty disk pages handled?",
            limit=5,
        )
        self.assertGreaterEqual(len(res_wal.hits), 1)
        self.assertEqual(res_wal.hits[0].file_path, "src/storage/wal_writer.rs")

    # ── 4. Queries Involving Comments and Docstrings ─────────────────────────

    def test_04_queries_matching_comments_and_docstrings(self):
        res_comment = self.retriever.search("remove stale key-value pair from doubly linked list", limit=5)
        self.assertGreaterEqual(len(res_comment.hits), 1)
        self.assertEqual(
            res_comment.hits[0].chunk_id,
            "pkg/cache/lru_eviction.go::LRUCache.EvictOldestEntry@whole",
        )
        self.assertIn("docstring", res_comment.hits[0].matched_fields)

        res_doc = self.retriever.search("expiration timestamps and malformed cryptographic signatures", limit=5)
        top_ids = [h.chunk_id for h in res_doc.hits[:2]]
        self.assertTrue(
            any("JwtTokenValidator" in cid for cid in top_ids),
            f"Expected JwtTokenValidator chunks in top 2, got {top_ids}",
        )

    # ── 5. Common-Word Noise & Programming Keyword Filtering ─────────────────

    def test_05_common_word_noise_and_programming_keywords_filtered(self):
        res_noise = self.retriever.search("def class return self if for while in True False None", limit=5)
        self.assertEqual(len(res_noise.hits), 0)
        self.assertEqual(res_noise.normalized_terms, [])

        res_mixed = self.retriever.search("def function return if for hexdigest secret_key", limit=5)
        self.assertGreaterEqual(len(res_mixed.hits), 1)
        self.assertEqual(
            res_mixed.hits[0].chunk_id,
            "src/auth/jwt_token.py::JwtTokenValidator.verify_bearer_token@whole",
        )
        self.assertTrue(all(h.file_path != "src/utils/noise_padding.py" for h in res_mixed.hits))

    # ── 6. Empty Queries and No-Result Cases ─────────────────────────────────

    def test_06_empty_queries_and_no_result_cases(self):
        for empty_q in ("", "   ", "\n\t"):
            res = self.retriever.search(empty_q)
            self.assertEqual(res.hits, [])
            self.assertEqual(res.normalized_terms, [])

        res_none = self.retriever.search("quantum entanglement blockchain neural synthesizer", limit=5)
        self.assertEqual(res_none.hits, [])

        empty_retriever = KeywordRetriever(chunks=[])
        res_empty_idx = empty_retriever.search("verify_bearer_token")
        self.assertEqual(res_empty_idx.hits, [])
        self.assertEqual(res_empty_idx.total_chunks_indexed, 0)

    # ── 7. Multiple Programming Languages & Language/File Filtering ──────────

    def test_07_multiple_programming_languages_and_filters(self):
        lang_queries = {
            "python": ("verify_bearer_token", "src/auth/jwt_token.py"),
            "typescript": ("computeNextRetryDelay", "src/billing/retry_policy.ts"),
            "go": ("EvictOldestEntry", "pkg/cache/lru_eviction.go"),
            "rust": ("fsync_journal_segment", "src/storage/wal_writer.rs"),
        }
        for expected_lang, (q, expected_file) in lang_queries.items():
            res = self.retriever.search(q, limit=3)
            self.assertGreaterEqual(len(res.hits), 1, f"No hit for {expected_lang} query {q!r}")
            self.assertEqual(res.hits[0].language, expected_lang)
            self.assertEqual(res.hits[0].file_path, expected_file)

        res_only_go = self.retriever.search("cache capacity", language="go")
        self.assertTrue(all(h.language == "go" for h in res_only_go.hits))
        self.assertGreaterEqual(len(res_only_go.hits), 1)

        res_file = self.retriever.search("token", file_constraint="src/auth/jwt_token.py")
        self.assertTrue(all(h.file_path == "src/auth/jwt_token.py" for h in res_file.hits))
        self.assertGreaterEqual(len(res_file.hits), 1)

    # ── 8. Stable Chunk IDs, Provenance & InMemoryGraphDB Compatibility ──────

    def test_08_stable_chunk_ids_provenance_and_snippet_conversion(self):
        res = self.retriever.search("computeNextRetryDelay", limit=3)
        hit = res.hits[0]
        canonical_chunk = self.index.chunk_map()[hit.chunk_id]

        self.assertEqual(hit.chunk_id, canonical_chunk.id)
        self.assertEqual(hit.file_path, canonical_chunk.file_path)
        self.assertEqual(hit.language, canonical_chunk.metadata.language)
        self.assertEqual(hit.qualified_name, canonical_chunk.qualified_name)
        self.assertEqual(hit.entity_id, canonical_chunk.entity_id)
        self.assertEqual(hit.start_line, canonical_chunk.start_line)
        self.assertEqual(hit.end_line, canonical_chunk.end_line)
        self.assertEqual(hit.text, canonical_chunk.text)
        self.assertIs(hit.chunk, canonical_chunk)

        snippet = hit.to_code_snippet()
        self.assertIsInstance(snippet, RetrievedCodeSnippet)
        self.assertEqual(snippet.chunk_id, canonical_chunk.id)
        self.assertEqual(snippet.text, canonical_chunk.text)
        self.assertEqual(snippet.file_path, canonical_chunk.file_path)
        self.assertEqual(snippet.start_line, canonical_chunk.start_line)
        self.assertEqual(snippet.end_line, canonical_chunk.end_line)
        self.assertGreater(snippet.relevance_score, 0.0)

        ingestor = Neo4jIngestor.in_memory(Neo4jConfig(repo_name="kw_test"))
        ingestor.ingest(self.index)
        db_retriever = KeywordRetriever(memory_db=ingestor.memory_db)
        db_res = db_retriever.search("exponential backoff with jitter", limit=3)
        self.assertGreaterEqual(len(db_res.hits), 1)
        self.assertEqual(db_res.hits[0].file_path, "src/billing/retry_policy.ts")


if __name__ == "__main__":
    unittest.main()
