import _bootstrap  # noqa: F401

import os
import tempfile
import textwrap
import unittest
from typing import Any, Dict, List, Union

from code_indexer import (
    AllowedRelationshipType,
    ChunkerConfig,
    CodeRetriever,
    ContextBuilder,
    ContextConfig,
    CYPHER_TEMPLATES,
    DiscoveryConfig,
    GraphEntityHit,
    GraphQueryEngine,
    GraphRetrievalResult,
    GraphRetriever,
    InMemoryGraphDB,
    MAX_RESULT_LIMIT,
    MAX_TRAVERSAL_DEPTH,
    Neo4jConfig,
    Neo4jIngestor,
    QueryContext,
    QueryIntent,
    QueryPlanner,
    QuerySpec,
    QueryUnderstandingService,
    QueryValidationError,
    TemplateId,
    TraversalDirection,
    build_bounded_traversal_cypher,
    index_repository,
    validate_query_spec,
)


def src_of(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


class MockLLMProvider:
    """Deterministic mock LLM provider implementing ``LLMProvider.parse_question``."""

    def __init__(self, payload: Union[str, Dict[str, Any]]) -> None:
        self.payload = payload
        self.calls: List[str] = []

    def parse_question(self, question: str, schema: Dict[str, Any]) -> Union[str, Dict[str, Any]]:
        self.calls.append(question)
        return self.payload


class MockAnswerGenerator:
    """Mock downstream LLM answer-generation component implementing ``AnswerGenerator``."""

    def __init__(self) -> None:
        self.received_contexts: List[QueryContext] = []

    def generate_answer(self, context: QueryContext) -> str:
        self.received_contexts.append(context)
        snippets = [s.chunk_id for s in context.snippets]
        return f"Answer for '{context.question}' using {len(snippets)} snippets: {', '.join(snippets)}"


class GraphQueryEngineTests(unittest.TestCase):
    """Unit & integration tests for the Phase 3 Graph-Based Query Engine (all 18 required scenarios)."""

    REPO_FILES = {
        "src/payments/gateway.py": src_of('''
            class PaymentGateway:
                """Base payment gateway interface."""

                def authorize(self, amount: int) -> bool:
                    return amount > 0


            class StripeGateway(PaymentGateway):
                """Stripe payment gateway implementation."""

                def charge(self, amount: int) -> bool:
                    if not self.authorize(amount):
                        return False
                    return self.validate_amount(amount)

                def validate_amount(self, amount: int) -> bool:
                    return amount > 0 and amount < 100000
        '''),
        "src/orders/checkout.py": src_of('''
            import logging
            from payments.gateway import StripeGateway

            def audit_order(order_id: str) -> None:
                logging.info(order_id)

            def process_checkout(order_id: str, amount: int) -> bool:
                """Processes a customer order checkout and charges the gateway."""
                gateway = StripeGateway()
                ok = gateway.charge(amount)
                if ok:
                    audit_order(order_id)
                return ok
        '''),
        "src/api/routes.py": src_of('''
            from orders.checkout import process_checkout

            def handle_checkout_request(order_id: str, amount: int) -> dict:
                """HTTP endpoint handler for checkout."""
                success = process_checkout(order_id, amount)
                return {"order_id": order_id, "success": success}
        '''),
        # Ambiguous symbol `validate` in two different modules
        "src/orders/validator.py": src_of('''
            def validate(order_id: str) -> bool:
                """Validates an order identifier."""
                return bool(order_id)
        '''),
        "src/users/validator.py": src_of('''
            def validate(user_id: str) -> bool:
                """Validates a user identifier."""
                return user_id.startswith("usr_")
        '''),
        # Class split across multiple chunks (@header.1, @body.1, method chunks)
        "src/reports/ledger.py": src_of('''
            class LedgerReport:
                """Generates multi-part financial ledger summaries."""

                DEFAULT_CURRENCY = "USD"
                MAX_ROWS = 1000

                def build_summary(self, entries: list[int]) -> int:
                    total = sum(entries)
                    return self.format_total(total)

                def format_total(self, total: int) -> int:
                    return total
        '''),
    }

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.repo_root = cls._tmpdir.name
        for rel, content in cls.REPO_FILES.items():
            full = os.path.join(cls.repo_root, *rel.split("/"))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as fh:
                fh.write(content)

        cls.index = index_repository(
            cls.repo_root,
            DiscoveryConfig(source_roots=("src",)),
            ChunkerConfig(max_chunk_size=260, split_classes_into_methods=True),
        )
        cls.ingestor = Neo4jIngestor.in_memory(Neo4jConfig(repo_id="repo::shop", repo_name="shop_service"))
        cls.ingestor.ingest(cls.index)
        cls.db: InMemoryGraphDB = cls.ingestor.memory_db  # type: ignore
        cls.engine = GraphQueryEngine(
            memory_db=cls.db,
            repository_index=cls.index,
            repo_root=cls.repo_root,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    # ── 1. Exact Symbol Lookup ───────────────────────────────────────────────

    def test_01_exact_symbol_lookup(self):
        ctx = self.engine.retrieve("Where is function process_checkout defined?")
        self.assertEqual(ctx.query_spec.intent, QueryIntent.SYMBOL_LOOKUP)
        self.assertEqual(ctx.query_spec.target_symbol, "process_checkout")
        entity_ids = [e["id"] for e in ctx.target_symbols]
        self.assertIn("src/orders/checkout.py::process_checkout", entity_ids)
        self.assertTrue(any("def process_checkout" in s.text for s in ctx.snippets))
        self.assertEqual(ctx.snippets[0].file_path, "src/orders/checkout.py")

    # ── 2. Qualified Symbol Lookup ───────────────────────────────────────────

    def test_02_qualified_symbol_lookup(self):
        ctx = self.engine.retrieve("Show the implementation of payments.gateway.StripeGateway.charge")
        self.assertEqual(ctx.query_spec.intent, QueryIntent.SYMBOL_LOOKUP)
        self.assertEqual(ctx.query_spec.qualified_name, "payments.gateway.StripeGateway.charge")
        entity_ids = [e["id"] for e in ctx.target_symbols]
        self.assertEqual(entity_ids[0], "src/payments/gateway.py::StripeGateway.charge")
        self.assertTrue(any("validate_amount" in s.text for s in ctx.snippets))

    # ── 3. Finding Callers ───────────────────────────────────────────────────

    def test_03_finding_callers(self):
        ctx = self.engine.retrieve("Which functions call process_checkout?")
        self.assertEqual(ctx.query_spec.intent, QueryIntent.CALLERS)
        self.assertEqual(ctx.query_spec.direction, TraversalDirection.INCOMING)
        snippet_entities = {eid for s in ctx.snippets for eid in s.entity_ids}
        self.assertIn("src/orders/checkout.py::process_checkout", snippet_entities)
        self.assertIn("src/api/routes.py::handle_checkout_request", snippet_entities)
        self.assertTrue(
            any(
                e.rel_type == "CALLS"
                and e.source_id == "src/api/routes.py::handle_checkout_request"
                and e.target_id == "src/orders/checkout.py::process_checkout"
                for e in ctx.graph_edges
            )
        )

    # ── 4. Finding Callees (Internal & External) ─────────────────────────────

    def test_04_finding_callees(self):
        ctx = self.engine.retrieve("What functions does process_checkout call?")
        self.assertEqual(ctx.query_spec.intent, QueryIntent.CALLEES)
        self.assertEqual(ctx.query_spec.direction, TraversalDirection.OUTGOING)
        snippet_entities = {eid for s in ctx.snippets for eid in s.entity_ids}
        self.assertIn("src/orders/checkout.py::audit_order", snippet_entities)
        self.assertIn("src/payments/gateway.py::StripeGateway.charge", snippet_entities)

        # Verify external callee tracking on audit_order -> logging.info
        ctx_ext = self.engine.retrieve("What does audit_order call?")
        self.assertTrue(
            any(
                e.rel_type == "CALLS_EXTERNAL" and e.target_name == "logging.info"
                for e in ctx_ext.graph_edges
            )
        )

    # ── 5. Bounded Multi-Hop Dependency Traversal ────────────────────────────

    def test_05_bounded_dependency_traversal_and_shortest_path(self):
        ctx = self.engine.retrieve("Trace the dependency path from handle_checkout_request up to 3 hops")
        self.assertEqual(ctx.query_spec.intent, QueryIntent.DEPENDENCY_TRACE)
        self.assertGreaterEqual(len(ctx.graph_paths), 1)
        # Should reach StripeGateway.validate_amount in 3 hops:
        # handle_checkout_request -> process_checkout -> StripeGateway.charge -> StripeGateway.validate_amount
        reached_ids = {eid for s in ctx.snippets for eid in s.entity_ids}
        self.assertIn("src/orders/checkout.py::process_checkout", reached_ids)
        self.assertIn("src/payments/gateway.py::StripeGateway.charge", reached_ids)
        self.assertIn("src/payments/gateway.py::StripeGateway.validate_amount", reached_ids)

        # Verify shortest path between two specific symbols
        ctx_between = self.engine.retrieve(
            "Trace the path between `handle_checkout_request` and `validate_amount`"
        )
        self.assertTrue(
            any(
                "handle_checkout_request" in p.summary and "validate_amount" in p.summary
                for p in ctx_between.graph_paths
            )
        )

    # ── 6. Import Relationship Traversal ─────────────────────────────────────

    def test_06_import_traversal(self):
        ctx = self.engine.retrieve("What modules or symbols does src/orders/checkout.py import?")
        self.assertEqual(ctx.query_spec.intent, QueryIntent.IMPORTS)
        import_edges = [
            e for e in ctx.graph_edges if e.rel_type in ("IMPORTS", "IMPORTS_EXTERNAL")
        ]
        self.assertGreaterEqual(len(import_edges), 2)
        targets = {e.target_name for e in import_edges}
        self.assertTrue(any("StripeGateway" in t for t in targets))
        self.assertIn("logging", targets)

    # ── 7. Inheritance Relationship Traversal ────────────────────────────────

    def test_07_inheritance_traversal(self):
        ctx = self.engine.retrieve("What classes inherit from PaymentGateway?")
        self.assertEqual(ctx.query_spec.intent, QueryIntent.INHERITANCE)
        snippet_entities = {eid for s in ctx.snippets for eid in s.entity_ids}
        self.assertIn("src/payments/gateway.py::PaymentGateway", snippet_entities)
        self.assertIn("src/payments/gateway.py::StripeGateway", snippet_entities)
        self.assertTrue(
            any(
                e.rel_type == "INHERITS"
                and e.source_id == "src/payments/gateway.py::StripeGateway"
                and e.target_id == "src/payments/gateway.py::PaymentGateway"
                for e in ctx.graph_edges
            )
        )

    # ── 8. File / Module Overview ────────────────────────────────────────────

    def test_08_file_or_module_overview(self):
        ctx = self.engine.retrieve("Give me a file overview of src/payments/gateway.py")
        self.assertEqual(ctx.query_spec.intent, QueryIntent.FILE_OVERVIEW)
        self.assertEqual(ctx.query_spec.file_constraint, "src/payments/gateway.py")
        snippet_entities = {eid for s in ctx.snippets for eid in s.entity_ids}
        self.assertIn("src/payments/gateway.py::PaymentGateway", snippet_entities)
        self.assertIn("src/payments/gateway.py::StripeGateway", snippet_entities)
        self.assertIn("src/payments/gateway.py::StripeGateway.charge", snippet_entities)

    # ── 9. Mapping Graph Entities to Source Chunks ───────────────────────────

    def test_09_mapping_graph_entities_to_source_chunks(self):
        ctx = self.engine.retrieve("Where is `handle_checkout_request` defined?")
        self.assertGreaterEqual(len(ctx.snippets), 1)
        snip = ctx.snippets[0]
        self.assertEqual(snip.chunk_id, "src/api/routes.py::handle_checkout_request@whole")
        self.assertIn("src/api/routes.py::handle_checkout_request", snip.entity_ids)
        self.assertEqual(snip.file_path, "src/api/routes.py")
        self.assertEqual(snip.start_line, 3)
        self.assertEqual(snip.end_line, 6)
        self.assertIn("def handle_checkout_request", snip.text)

    # ── 10. Symbols Spanning Multiple Chunks ─────────────────────────────────

    def test_10_symbols_spanning_multiple_chunks(self):
        # LedgerReport was split into @header.1, @body.1, and method chunks due to split_classes_into_methods=True
        ledger_ent = self.index.entity_map()["src/reports/ledger.py::LedgerReport"]
        self.assertGreater(len(ledger_ent.chunk_ids), 1)

        ctx = self.engine.retrieve("Where is `LedgerReport` defined?")
        retrieved_chunk_ids = [s.chunk_id for s in ctx.snippets if s.file_path == "src/reports/ledger.py"]
        self.assertIn("src/reports/ledger.py::LedgerReport@header.1", retrieved_chunk_ids)
        self.assertTrue(
            any("build_summary" in cid or "body" in cid for cid in retrieved_chunk_ids),
            f"Expected multi-chunk parts for LedgerReport, got: {retrieved_chunk_ids}",
        )

    # ── 11. Duplicate Elimination ────────────────────────────────────────────

    def test_11_duplicate_chunk_elimination(self):
        # Querying dependencies of process_checkout hits StripeGateway.charge via both direct callee and path
        ctx = self.engine.retrieve("Trace dependencies of `process_checkout`")
        chunk_ids = [s.chunk_id for s in ctx.snippets]
        self.assertEqual(len(chunk_ids), len(set(chunk_ids)), "Duplicate chunk_ids found in assembled context!")

    # ── 12. Unknown and Ambiguous Symbols ────────────────────────────────────

    def test_12_unknown_and_ambiguous_symbols(self):
        # A. Unknown symbol -> graceful empty result + unresolved warning, never crashes
        ctx_unknown = self.engine.retrieve("Where is `non_existent_magic_symbol_xyz` defined?")
        self.assertIn("non_existent_magic_symbol_xyz", ctx_unknown.unresolved_symbols)
        self.assertTrue(any("Unresolved target symbol" in lim for lim in ctx_unknown.limitations))

        # B. Ambiguous symbol `validate` without file constraint -> detects ambiguity and lists candidates
        ctx_ambig = self.engine.retrieve("Where is `validate` defined?")
        self.assertEqual(len(ctx_ambig.ambiguous_symbols), 2)
        ambig_qnames = {a["qualified_name"] for a in ctx_ambig.ambiguous_symbols}
        self.assertIn("orders.validator.validate", ambig_qnames)
        self.assertIn("users.validator.validate", ambig_qnames)
        self.assertTrue(any("matched 2 definitions" in lim for lim in ctx_ambig.limitations))

        # C. Ambiguous symbol `validate` WITH file constraint -> automatically disambiguates!
        ctx_disambig = self.engine.retrieve("Where is `validate` defined in src/users/validator.py?")
        self.assertEqual(len(ctx_disambig.ambiguous_symbols), 0)
        self.assertEqual(ctx_disambig.target_symbols[0]["qualified_name"], "users.validator.validate")
        self.assertEqual(ctx_disambig.snippets[0].file_path, "src/users/validator.py")

    # ── 13. Invalid Structured LLM Output Rejection ──────────────────────────

    def test_13_invalid_structured_llm_output_rejected(self):
        # Unsupported intent (e.g. vector_embedding_search) must raise QueryValidationError
        bad_llm = MockLLMProvider({"intent": "vector_embedding_search", "target_symbol": "foo"})
        qu = QueryUnderstandingService(llm_provider=bad_llm)
        with self.assertRaises(QueryValidationError):
            qu.understand("Find similar code to foo")

        # Raw Cypher in QuerySpec JSON from untrusted LLM output is rejected
        with self.assertRaises(QueryValidationError):
            validate_query_spec({"intent": "symbol_lookup", "cypher": "MATCH (n) DETACH DELETE n"})

        # Conceptual question without graph symbols reports semantic retrieval limitation
        ctx_concept = self.engine.retrieve("Explain the theoretical pros and cons of microservices")
        self.assertTrue(ctx_concept.query_spec.is_conceptual_only)
        self.assertTrue(
            any("Semantic/vector code retrieval is not enabled" in lim for lim in ctx_concept.limitations)
        )

    # ── 14. Traversal-Depth and Result-Count Enforcement ─────────────────────

    def test_14_traversal_depth_and_result_count_enforcement(self):
        # Untrusted LLM requesting max_depth=999 and max_results=50000 is strictly clamped
        raw = {
            "intent": "dependency_trace",
            "target_symbol": "process_checkout",
            "max_depth": 999,
            "max_results": 50000,
        }
        spec = validate_query_spec(raw)
        self.assertEqual(spec.max_depth, MAX_TRAVERSAL_DEPTH)
        self.assertEqual(spec.max_results, MAX_RESULT_LIMIT)

        # build_bounded_traversal_cypher clamps negative or excessive depths to [1, MAX_TRAVERSAL_DEPTH]
        q_high = build_bounded_traversal_cypher(TemplateId.DEPENDENCY_TRACE_OUTGOING, 99)
        self.assertIn(f"*1..{MAX_TRAVERSAL_DEPTH}", q_high)
        q_low = build_bounded_traversal_cypher(TemplateId.DEPENDENCY_TRACE_OUTGOING, -5)
        self.assertIn("*1..1", q_low)

    # ── 15. Attempts to Inject Cypher Through User Input ─────────────────────

    def test_15_cypher_injection_prevention(self):
        malicious_input = "process_checkout' OR 1=1 WITH * MATCH (n) DETACH DELETE n //"
        ctx = self.engine.retrieve(malicious_input)
        # Verify the database was not mutated or wiped
        self.assertGreater(len(self.db.nodes), 15)
        # Verify every planned query uses $parameters and never interpolates the raw user string
        for pq in ctx.executed_queries:
            self.assertNotIn("DETACH DELETE", pq.cypher)
            self.assertNotIn("1=1", pq.cypher)

    # ── 16. Missing or Stale Source References ───────────────────────────────

    def test_16_missing_or_stale_source_references(self):
        # Construct a GraphEntityHit referencing a missing chunk ID
        ghost_entity = GraphEntityHit(
            id="src/api/routes.py::handle_checkout_request",
            name="handle_checkout_request",
            local_qualname="handle_checkout_request",
            qualified_name="api.routes.handle_checkout_request",
            kind="function",
            language="python",
            file_path="src/api/routes.py",
            start_line=3,
            end_line=6,
            def_line=3,
            header_end_line=3,
            signature="def handle_checkout_request(order_id: str, amount: int) -> dict",
            primary_chunk_id="src/api/routes.py::ghost_chunk@whole",
            chunk_ids=["src/api/routes.py::ghost_chunk@whole"],
            role="seed",
            hop_distance=0,
        )
        g_res = GraphRetrievalResult(
            seed_entities=[ghost_entity],
            entities=[ghost_entity],
        )

        # 1. Without disk fallback or index fallback, CodeRetriever must report missing_chunk_ids and NEVER fabricate code
        empty_db = InMemoryGraphDB()
        code_ret = CodeRetriever(repository_index=None, memory_db=empty_db, repo_root=None)
        c_res = code_ret.retrieve_chunks(g_res)
        self.assertEqual(len(c_res.snippets), 0)
        self.assertIn("src/api/routes.py::ghost_chunk@whole", c_res.missing_chunk_ids)

        # 2. Stale file detection when on-disk file is truncated below entity end_line (line 6 > 1 line)
        with tempfile.TemporaryDirectory() as stale_dir:
            stale_file = os.path.join(stale_dir, "src", "api", "routes.py")
            os.makedirs(os.path.dirname(stale_file), exist_ok=True)
            with open(stale_file, "w", encoding="utf-8") as fh:
                fh.write("# truncated single line file\n")
            real_ent = GraphEntityHit(
                id="src/api/routes.py::handle_checkout_request",
                name="handle_checkout_request",
                local_qualname="handle_checkout_request",
                qualified_name="api.routes.handle_checkout_request",
                kind="function",
                language="python",
                file_path="src/api/routes.py",
                start_line=3,
                end_line=6,
                def_line=3,
                header_end_line=3,
                signature="def handle_checkout_request(order_id: str, amount: int) -> dict",
                primary_chunk_id="src/api/routes.py::handle_checkout_request@whole",
                chunk_ids=["src/api/routes.py::handle_checkout_request@whole"],
                role="seed",
                hop_distance=0,
            )
            g_res_real = GraphRetrievalResult(seed_entities=[real_ent], entities=[real_ent])
            code_ret_disk = CodeRetriever(repository_index=None, memory_db=self.db, repo_root=stale_dir)
            c_res_disk = code_ret_disk.retrieve_chunks(g_res_real)
            self.assertEqual(len(c_res_disk.snippets), 0)
            self.assertEqual(len(c_res_disk.stale_references), 1)
            self.assertIn("truncated below line 6", c_res_disk.stale_references[0])

    # ── 17. Neo4j Connection Errors ──────────────────────────────────────────

    def test_17_neo4j_connection_errors_handled_gracefully(self):
        class FailingDriver:
            def session(self, **kwargs):
                raise ConnectionError("Neo4j Bolt connection refused at localhost:7687")

        engine = GraphQueryEngine(driver=FailingDriver(), memory_db=None, repository_index=self.index)
        ctx = engine.retrieve("Where is `process_checkout` defined?")
        self.assertGreaterEqual(len(ctx.limitations), 1)
        self.assertTrue(any("ConnectionError" in lim for lim in ctx.limitations))

    # ── 18. End-to-End Multi-File Retrieval & Evaluation Benchmark ───────────

    def test_18_end_to_end_multi_file_retrieval_and_evaluation_benchmark(self):
        mock_ans = MockAnswerGenerator()
        engine = GraphQueryEngine(
            memory_db=self.db,
            repository_index=self.index,
            repo_root=self.repo_root,
            answer_generator=mock_ans,
            context_config=ContextConfig(max_chunks=8, max_context_chars=6000),
        )

        # Verify query() integration with existing AnswerGenerator
        result = engine.query("What functions does `handle_checkout_request` call?")
        self.assertIsNotNone(result["answer"])
        self.assertIn("handle_checkout_request", result["answer"])
        ctx: QueryContext = result["context"]
        files_in_context = {s.file_path for s in ctx.snippets}
        self.assertIn("src/api/routes.py", files_in_context)
        self.assertIn("src/orders/checkout.py", files_in_context)

        # Verify graph-based ranking prioritizes direct 1-hop callees and the seed symbol
        top_entities = {eid for s in ctx.snippets[:2] for eid in s.entity_ids}
        self.assertIn("src/api/routes.py::handle_checkout_request", top_entities)
        self.assertIn("src/orders/checkout.py::process_checkout", top_entities)

        # Run evaluation benchmark across 8 realistic questions
        eval_cases = [
            {
                "question": "Where is `process_checkout` defined?",
                "expected_intent": QueryIntent.SYMBOL_LOOKUP,
                "expected_entities": {"src/orders/checkout.py::process_checkout"},
            },
            {
                "question": "Which functions call `process_checkout`?",
                "expected_intent": QueryIntent.CALLERS,
                "expected_entities": {
                    "src/orders/checkout.py::process_checkout",
                    "src/api/routes.py::handle_checkout_request",
                },
            },
            {
                "question": "What functions does `process_checkout` call?",
                "expected_intent": QueryIntent.CALLEES,
                "expected_entities": {
                    "src/orders/checkout.py::process_checkout",
                    "src/orders/checkout.py::audit_order",
                    "src/payments/gateway.py::StripeGateway.charge",
                },
            },
            {
                "question": "Trace the dependency chain starting from `handle_checkout_request` up to 3 hops",
                "expected_intent": QueryIntent.DEPENDENCY_TRACE,
                "expected_entities": {
                    "src/api/routes.py::handle_checkout_request",
                    "src/orders/checkout.py::process_checkout",
                    "src/payments/gateway.py::StripeGateway.charge",
                },
            },
            {
                "question": "What does src/orders/checkout.py import?",
                "expected_intent": QueryIntent.IMPORTS,
                "expected_entities": {"src/payments/gateway.py::StripeGateway"},
            },
            {
                "question": "Which classes inherit from `PaymentGateway`?",
                "expected_intent": QueryIntent.INHERITANCE,
                "expected_entities": {
                    "src/payments/gateway.py::PaymentGateway",
                    "src/payments/gateway.py::StripeGateway",
                },
            },
            {
                "question": "Give an overview of file src/payments/gateway.py",
                "expected_intent": QueryIntent.FILE_OVERVIEW,
                "expected_entities": {
                    "src/payments/gateway.py::PaymentGateway",
                    "src/payments/gateway.py::StripeGateway",
                },
            },
            {
                "question": "What is the overall architecture of the repository?",
                "expected_intent": QueryIntent.ARCHITECTURE,
                "expected_entities": {"src/orders/checkout.py::process_checkout"},
            },
        ]

        intent_hits = 0
        total_recall = 0.0
        latencies_ms = []
        for case in eval_cases:
            c = engine.retrieve(case["question"])
            if c.query_spec.intent == case["expected_intent"]:
                intent_hits += 1
            got_entities = {eid for s in c.snippets for eid in s.entity_ids} | {t["id"] for t in c.target_symbols}
            expected_ents = case["expected_entities"]
            recall = len(got_entities & expected_ents) / len(expected_ents)
            total_recall += recall
            latencies_ms.append(c.metrics.total_ms)
            self.assertGreaterEqual(
                recall,
                1.0,
                f"Failed recall for '{case['question']}': expected {expected_ents}, got {got_entities}",
            )

        self.assertEqual(intent_hits, len(eval_cases))
        avg_recall = total_recall / len(eval_cases)
        self.assertEqual(avg_recall, 1.0)
        self.assertLess(max(latencies_ms), 500.0)


if __name__ == "__main__":
    unittest.main()
