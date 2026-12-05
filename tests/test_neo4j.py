import _bootstrap  # noqa: F401

import tempfile
import textwrap
import unittest

from test_repository import TempRepo

from code_indexer import (
    ChunkerConfig,
    DiscoveryConfig,
    InMemoryGraphDB,
    Neo4jConfig,
    Neo4jIngestor,
    build_cypher_plan,
    index_repository,
)


def src_of(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


class Neo4jCypherIngestionTests(unittest.TestCase):
    SAMPLE_FILES = {
        "src/db.ts": src_of('''
            export class Database {
                query(sql: string): string[] {
                    return [sql];
                }
            }
        '''),
        "src/user_repo.ts": src_of('''
            import { Database } from "./db";

            export class BaseRepo {
                log(msg: string): void {}
            }

            export class UserRepo extends BaseRepo {
                constructor(private db: Database) {
                    super();
                }

                findUser(id: string): string[] {
                    this.log(id);
                    return this.db.query("SELECT * FROM users WHERE id = '1'");
                }
            }
        '''),
        "workers/sync.py": src_of('''
            import os

            class SyncWorker:
                """Synchronizes user records."""

                def run(self) -> str:
                    return os.getcwd()
        '''),
    }

    def test_cypher_plan_generates_schema_nodes_and_edges(self):
        with TempRepo(self.SAMPLE_FILES) as r:
            idx = index_repository(
                r.root,
                DiscoveryConfig(source_roots=("src",)),
                ChunkerConfig(split_classes_into_methods=True),
            )
        cfg = Neo4jConfig(
            repo_id="repo::demo",
            repo_name="demo_app",
            enable_vector_index=True,
            vector_dimensions=768,
            vector_similarity="cosine",
        )
        plan = build_cypher_plan(idx, cfg)

        # Verify schema constraints, B-tree indexes, fulltext indexes, and vector index
        schema_stmts = [s for s in plan.statements if s.category == "schema"]
        self.assertGreaterEqual(len(schema_stmts), 12)
        joined_schema = "\n".join(s.query for s in schema_stmts)
        self.assertIn("CREATE CONSTRAINT entity_id_unique IF NOT EXISTS", joined_schema)
        self.assertIn("CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS", joined_schema)
        self.assertIn("CREATE FULLTEXT INDEX chunk_fulltext_idx IF NOT EXISTS", joined_schema)
        self.assertIn("CREATE VECTOR INDEX chunk_vector_idx IF NOT EXISTS", joined_schema)
        self.assertIn("`vector.dimensions`: 768", joined_schema)

        # Verify standalone .cypher script generation & string escaping
        script = plan.to_cypher_script(include_comments=True)
        self.assertIn("MERGE (r:Repository {id: 'repo::demo'})", script)
        self.assertIn("SET e:Class", script)
        self.assertIn("SET e:Method", script)
        self.assertIn("WHERE id = \\'1\\'", script)  # single quotes inside SQL string properly escaped

    def test_in_memory_graph_ingestion_and_retrieval_readiness_queries(self):
        with TempRepo(self.SAMPLE_FILES) as r:
            idx = index_repository(
                r.root,
                DiscoveryConfig(source_roots=("src",)),
                ChunkerConfig(split_classes_into_methods=True),
            )

        ingestor = Neo4jIngestor.in_memory(Neo4jConfig(repo_id="repo::demo", repo_name="demo_app"))
        result = ingestor.ingest(idx)

        self.assertIsNotNone(result.integrity)
        self.assertTrue(result.integrity["ok"], f"Integrity failed: {result.integrity}")
        self.assertEqual(result.files_ingested, 3)
        self.assertEqual(result.files_skipped_unchanged, 0)

        db: InMemoryGraphDB = ingestor.memory_db  # type: ignore
        labels = db.count_nodes_by_label()
        self.assertEqual(labels["Repository"], 1)
        self.assertEqual(labels["Module"], 3)
        self.assertIn("Class", labels)
        self.assertIn("Method", labels)
        self.assertIn("Chunk", labels)
        self.assertIn("ExternalSymbol", labels)

        # 1. Verify internal CALLS resolution: UserRepo.findUser -> BaseRepo.log & Database.query
        callees = db.get_callees("src/user_repo.ts::UserRepo.findUser")
        callee_ids = {n.id for n in callees}
        self.assertIn("src/user_repo.ts::BaseRepo.log", callee_ids)
        self.assertIn("src/db.ts::Database.query", callee_ids)

        callers_of_query = db.get_callers("src/db.ts::Database.query")
        self.assertEqual([n.id for n in callers_of_query], ["src/user_repo.ts::UserRepo.findUser"])

        # 2. Verify INHERITS resolution: UserRepo -> BaseRepo
        subclasses = db.get_subclasses("src/user_repo.ts::BaseRepo")
        self.assertEqual([n.id for n in subclasses], ["src/user_repo.ts::UserRepo"])

        # 3. Verify external symbol call tracking: SyncWorker.run -> os.getcwd
        ext_callees = db.get_callees("workers/sync.py::SyncWorker.run", include_external=True)
        self.assertEqual([n.properties["name"] for n in ext_callees], ["os.getcwd"])

        # 4. Verify NEXT_CHUNK context window expansion & parent header lookup
        ctx = db.get_chunk_context_window("src/user_repo.ts::UserRepo.findUser@whole", window=1)
        self.assertEqual(ctx["parent_header_chunks"], ["src/user_repo.ts::UserRepo@header.1"])
        self.assertIn("src/user_repo.ts::UserRepo.findUser", ctx["owning_entities"])
        self.assertTrue(len(ctx["previous_chunks"]) >= 1)
        self.assertIn("user_repo.BaseRepo.log", ctx["callees"])
        self.assertIn("db.Database.query", ctx["callees"])

    def test_incremental_reingestion_skips_unchanged_and_prunes_deleted_files(self):
        with TempRepo(self.SAMPLE_FILES) as r:
            idx1 = index_repository(r.root)

        ingestor = Neo4jIngestor.in_memory(Neo4jConfig(repo_id="repo::inc", repo_name="inc_app"))
        res1 = ingestor.ingest(idx1, incremental=True)
        self.assertEqual(res1.files_ingested, 3)
        self.assertEqual(res1.files_skipped_unchanged, 0)

        # Re-ingest identical index: all 3 files should be skipped
        res2 = ingestor.ingest(idx1, incremental=True)
        self.assertEqual(res2.files_ingested, 0)
        self.assertEqual(res2.files_skipped_unchanged, 3)
        self.assertEqual(res2.files_deleted_or_updated, 0)
        self.assertTrue(res2.integrity["ok"])

        # Modify workers/sync.py and delete src/db.ts
        updated_files = {
            "src/user_repo.ts": self.SAMPLE_FILES["src/user_repo.ts"],
            "workers/sync.py": self.SAMPLE_FILES["workers/sync.py"] + "\ndef extra_task():\n    return 42\n",
        }
        with TempRepo(updated_files) as r2:
            idx2 = index_repository(r2.root)

        res3 = ingestor.ingest(idx2, incremental=True)
        self.assertEqual(res3.files_ingested, 1)           # only workers/sync.py re-ingested
        self.assertEqual(res3.files_skipped_unchanged, 1)  # src/user_repo.ts skipped
        self.assertEqual(res3.files_deleted_or_updated, 2) # src/db.ts deleted + workers/sync.py updated
        self.assertNotIn("src/db.ts::<module>", ingestor.memory_db.nodes)
        self.assertIn("workers/sync.py::extra_task", ingestor.memory_db.nodes)

    def test_embedding_callback_populates_chunk_vectors(self):
        with TempRepo({"a.py": "def greet(name: str) -> str:\n    return f'hi {name}'\n"}) as r:
            idx = index_repository(r.root)

        def fake_embedder(texts):
            return [[float(len(t)), 0.5, -0.25] for t in texts]

        ingestor = Neo4jIngestor.in_memory(Neo4jConfig(vector_dimensions=3))
        ingestor.ingest(idx, embedding_fn=fake_embedder)
        chunk_node = ingestor.memory_db.nodes["a.py::greet@whole"]
        self.assertEqual(len(chunk_node.properties["embedding"]), 3)
        self.assertGreater(chunk_node.properties["embedding"][0], 10.0)

    def test_custom_driver_session_protocol_execution(self):
        """Verify that Neo4jIngestor works with a standard Neo4j driver `.session()` object."""
        recorded_queries = []

        class FakeSession:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def run(self, query, params=None):
                recorded_queries.append((query, params))
                return []

        class FakeDriver:
            def session(self, database=None):
                return FakeSession()

        with TempRepo({"app.py": "def main():\n    return 1\n"}) as r:
            idx = index_repository(r.root)

        ingestor = Neo4jIngestor(config=Neo4jConfig(repo_name="driver_test"), driver=FakeDriver(), memory_db=None)
        res = ingestor.ingest(idx, incremental=False)
        self.assertEqual(res.statements_executed, len(recorded_queries))
        self.assertTrue(any("MERGE (e:Entity" in q for q, _ in recorded_queries))
        self.assertTrue(any("MERGE (c:Chunk" in q for q, _ in recorded_queries))


if __name__ == "__main__":
    unittest.main()
