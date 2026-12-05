"""Neo4j (Cypher) Ingestion & Property Graph Layer for Code Intelligence & Graph RAG.

Turns a ``RepositoryIndex`` (Phase 1: Chunker & Parser) into a production-ready
Neo4j Property Graph (Phase 2: Ingestion) designed specifically for hybrid
Vector + Full-Text + Multi-Hop Graph Retrieval (Phase 3).

Key capabilities:
1. **Rich Property Graph Schema**:
   - Nodes: ``:Repository``, ``:Module``, ``:Entity`` (plus secondary label by kind:
     ``:Class``, ``:Method``, ``:Function``, ``:Struct``, ``:Interface``, ``:Trait``,
     ``:Impl``, ``:Enum``, ``:TypeAlias``, ``:Namespace``, ``:Constructor``),
     ``:Chunk``, and ``:ExternalSymbol``.
   - Relationships: ``:HAS_MODULE``, ``:DEFINES``, ``:CONTAINS``, ``:HAS_CHUNK``,
     ``:PRIMARY_CHUNK``, ``:DEFINED_IN_ENTITY``, ``:PARENT_CHUNK``, ``:NEXT_CHUNK``,
     ``:CALLS``, ``:CALLS_EXTERNAL``, ``:INHERITS``, ``:INHERITS_EXTERNAL``,
     ``:IMPORTS``, and ``:IMPORTS_EXTERNAL``.
2. **Idempotent Parameterized Cypher Batches (``UNWIND $rows AS row MERGE ...``)**:
   - Safe against injection/escaping issues and fast over Bolt/Neo4j Aura.
   - Groups ``:Entity`` nodes by ``EntityKind`` so secondary labels (e.g. ``:Entity:Method``)
     are applied natively in standard Cypher without requiring APOC.
3. **Standalone Human-Readable ``.cypher`` Script Export**:
   - ``build_cypher_plan(index).to_cypher_script()`` outputs a clean, commented
     ``.cypher`` script ready for ``cypher-shell`` or Neo4j Browser.
4. **Incremental Sync & Pluggable Embeddings**:
   - Tracks ``Module.content_hash`` to skip unchanged files and prune deleted/modified
     file subgraphs on re-indexing.
   - Accepts an optional ``embedding_fn(texts: List[str]) -> List[List[float]]`` to
     populate ``Chunk.embedding`` alongside a Neo4j 5 Vector Index.
5. **Built-In ``InMemoryGraphDB`` Emulator & Verifier**:
   - Executes the exact ingestion plan in-memory when no live Neo4j server is present,
     verifying graph integrity and exposing retrieval-ready traversal helpers.
"""
from __future__ import annotations

import collections
from collections import Counter
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from .models import (
    Chunk,
    Entity,
    EntityKind,
    GraphEdge,
    ModuleInfo,
    RepositoryIndex,
)

# Mapping from EntityKind to Neo4j PascalCase secondary node label
ENTITY_KIND_TO_LABEL: Dict[EntityKind, str] = {
    EntityKind.CLASS: "Class",
    EntityKind.STRUCT: "Struct",
    EntityKind.INTERFACE: "Interface",
    EntityKind.TRAIT: "Trait",
    EntityKind.IMPL: "Impl",
    EntityKind.ENUM: "Enum",
    EntityKind.TYPE_ALIAS: "TypeAlias",
    EntityKind.NAMESPACE: "Namespace",
    EntityKind.FUNCTION: "Function",
    EntityKind.METHOD: "Method",
    EntityKind.CONSTRUCTOR: "Constructor",
}

EmbeddingFn = Callable[[List[str]], List[List[float]]]


@dataclass(frozen=True)
class Neo4jConfig:
    """Configuration for Neo4j Cypher generation and database ingestion."""

    repo_id: str = "repo::default"
    repo_name: str = "default_repository"
    database: str = "neo4j"
    batch_size: int = 500
    enable_vector_index: bool = False
    vector_dimensions: int = 1536
    vector_similarity: str = "cosine"
    enable_fulltext_index: bool = True
    include_source_text: bool = True
    include_llm_text: bool = True

    def __post_init__(self) -> None:
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.vector_dimensions < 1:
            raise ValueError("vector_dimensions must be >= 1")
        if self.vector_similarity not in ("cosine", "euclidean"):
            raise ValueError("vector_similarity must be 'cosine' or 'euclidean'")


@dataclass
class CypherStatement:
    """One parameterized Cypher query step with human-readable documentation."""

    description: str
    category: str                  # "schema" | "cleanup" | "nodes" | "edges"
    query: str
    parameters: Dict[str, Any] = field(default_factory=dict)

    @property
    def row_count(self) -> int:
        rows = self.parameters.get("rows")
        if isinstance(rows, list):
            return len(rows)
        return 1 if self.parameters else 0

    def pretty(self) -> str:
        """Human-readable representation of this Cypher statement and its batch size."""
        rows_note = f" ({self.row_count} rows)" if "rows" in self.parameters else ""
        return f"// [{self.category.upper()}] {self.description}{rows_note}\n{self.query.strip()};"


@dataclass
class CypherIngestionPlan:
    """Complete, ordered set of Cypher statements to build/update the Neo4j graph."""

    config: Neo4jConfig
    statements: List[CypherStatement] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=dict)

    def to_cypher_script(self, include_comments: bool = True) -> str:
        """Render a standalone, human-readable `.cypher` script with inlined literals.

        Can be executed directly via `cypher-shell -f graph.cypher` or pasted into
        Neo4j Browser.
        """
        blocks: List[str] = []
        if include_comments:
            blocks.append(
                "// ════════════════════════════════════════════════════════════════════════════\n"
                f"// Neo4j Code Intelligence & Graph RAG Ingestion Script\n"
                f"// Repository : {self.config.repo_name} ({self.config.repo_id})\n"
                f"// Summary    : {self.stats.get('modules', 0)} modules, "
                f"{self.stats.get('entities', 0)} entities, "
                f"{self.stats.get('chunks', 0)} chunks, "
                f"{self.stats.get('relationships', 0)} relationships\n"
                "// ════════════════════════════════════════════════════════════════════════════"
            )

        for stmt in self.statements:
            inlined_query = _inline_cypher_parameters(stmt.query, stmt.parameters)
            if include_comments:
                rows_info = f" ({stmt.row_count} records)" if "rows" in stmt.parameters else ""
                blocks.append(f"// ── [{stmt.category.upper()}] {stmt.description}{rows_info} ──\n{inlined_query};")
            else:
                blocks.append(f"{inlined_query};")

        return "\n\n".join(blocks) + "\n"

    def save_cypher_script(self, file_path: str, include_comments: bool = True) -> None:
        """Write the standalone `.cypher` script to disk."""
        with open(file_path, "w", encoding="utf-8") as fh:
            fh.write(self.to_cypher_script(include_comments=include_comments))

    def pretty_summary(self) -> str:
        """Human-readable summary of the Cypher ingestion plan."""
        lines = [
            f"Neo4j Cypher Ingestion Plan — {self.config.repo_name} ({self.config.repo_id})",
            f"  Total Cypher Statements : {len(self.statements)}",
            f"  Schema / Index Steps    : {sum(1 for s in self.statements if s.category == 'schema')}",
            f"  Node Batch Steps        : {sum(1 for s in self.statements if s.category == 'nodes')}",
            f"  Edge Batch Steps        : {sum(1 for s in self.statements if s.category == 'edges')}",
            "  Graph Totals            :",
        ]
        for k, v in self.stats.items():
            lines.append(f"    • {k:<24}: {v}")
        return "\n".join(lines)


# ── Cypher Query Templates (Clean, Readable, Standard Neo4j 5 Cypher) ────────

def generate_schema_statements(config: Neo4jConfig) -> List[CypherStatement]:
    """Generate idempotent Neo4j 5 constraints, B-tree indexes, fulltext, and vector indexes."""
    stmts: List[CypherStatement] = [
        CypherStatement(
            description="Ensure unique constraint on Repository.id",
            category="schema",
            query=(
                "CREATE CONSTRAINT repo_id_unique IF NOT EXISTS\n"
                "FOR (r:Repository) REQUIRE r.id IS UNIQUE"
            ),
        ),
        CypherStatement(
            description="Ensure unique constraint on Module.id",
            category="schema",
            query=(
                "CREATE CONSTRAINT module_id_unique IF NOT EXISTS\n"
                "FOR (m:Module) REQUIRE m.id IS UNIQUE"
            ),
        ),
        CypherStatement(
            description="Ensure unique constraint on Entity.id",
            category="schema",
            query=(
                "CREATE CONSTRAINT entity_id_unique IF NOT EXISTS\n"
                "FOR (e:Entity) REQUIRE e.id IS UNIQUE"
            ),
        ),
        CypherStatement(
            description="Ensure unique constraint on Chunk.id",
            category="schema",
            query=(
                "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS\n"
                "FOR (c:Chunk) REQUIRE c.id IS UNIQUE"
            ),
        ),
        CypherStatement(
            description="Ensure unique constraint on ExternalSymbol.name",
            category="schema",
            query=(
                "CREATE CONSTRAINT external_symbol_name_unique IF NOT EXISTS\n"
                "FOR (x:ExternalSymbol) REQUIRE x.name IS UNIQUE"
            ),
        ),
        CypherStatement(
            description="Index Entity.qualified_name for fast symbol lookup",
            category="schema",
            query=(
                "CREATE INDEX entity_qualified_name_idx IF NOT EXISTS\n"
                "FOR (e:Entity) ON (e.qualified_name)"
            ),
        ),
        CypherStatement(
            description="Index Entity.name for short-name resolution",
            category="schema",
            query=(
                "CREATE INDEX entity_name_idx IF NOT EXISTS\n"
                "FOR (e:Entity) ON (e.name)"
            ),
        ),
        CypherStatement(
            description="Index Module.file_path for file-scoped queries",
            category="schema",
            query=(
                "CREATE INDEX module_file_path_idx IF NOT EXISTS\n"
                "FOR (m:Module) ON (m.file_path)"
            ),
        ),
        CypherStatement(
            description="Index Chunk.file_path and start_line for range lookups",
            category="schema",
            query=(
                "CREATE INDEX chunk_file_line_idx IF NOT EXISTS\n"
                "FOR (c:Chunk) ON (c.file_path, c.start_line)"
            ),
        ),
    ]

    if config.enable_fulltext_index:
        stmts.append(
            CypherStatement(
                description="Full-text BM25 index on Chunk source text, symbol, and signature",
                category="schema",
                query=(
                    "CREATE FULLTEXT INDEX chunk_fulltext_idx IF NOT EXISTS\n"
                    "FOR (c:Chunk) ON EACH [c.text, c.qualified_name, c.signature]"
                ),
            )
        )
        stmts.append(
            CypherStatement(
                description="Full-text BM25 index on Entity names, signatures, and docstrings",
                category="schema",
                query=(
                    "CREATE FULLTEXT INDEX entity_fulltext_idx IF NOT EXISTS\n"
                    "FOR (e:Entity) ON EACH [e.name, e.qualified_name, e.signature, e.docstring]"
                ),
            )
        )

    if config.enable_vector_index:
        stmts.append(
            CypherStatement(
                description=(
                    f"Vector index on Chunk.embedding "
                    f"({config.vector_dimensions} dims, {config.vector_similarity})"
                ),
                category="schema",
                query=(
                    "CREATE VECTOR INDEX chunk_vector_idx IF NOT EXISTS\n"
                    "FOR (c:Chunk) ON (c.embedding)\n"
                    "OPTIONS {\n"
                    "  indexConfig: {\n"
                    f"    `vector.dimensions`: {config.vector_dimensions},\n"
                    f"    `vector.similarity_function`: '{config.vector_similarity}'\n"
                    "  }\n"
                    "}"
                ),
            )
        )

    return stmts


def _chunked_batches(items: List[Dict[str, Any]], batch_size: int) -> Iterator[List[Dict[str, Any]]]:
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def build_cypher_plan(
    index: RepositoryIndex,
    config: Optional[Neo4jConfig] = None,
    embedding_fn: Optional[EmbeddingFn] = None,
    include_schema: bool = True,
) -> CypherIngestionPlan:
    """Build a complete, human-readable ``CypherIngestionPlan`` from a ``RepositoryIndex``.

    Every node and edge is emitted using idempotent ``MERGE`` queries over ``UNWIND $rows AS row``.
    """
    cfg = config or Neo4jConfig()
    statements: List[CypherStatement] = []

    if include_schema:
        statements.extend(generate_schema_statements(cfg))

    # 1. Upsert Repository root node
    repo_params = {
        "id": cfg.repo_id,
        "name": cfg.repo_name,
        "file_count": len(index.files),
        "entity_count": len(index.entities),
        "chunk_count": len(index.chunks),
        "edge_count": len(index.edges),
    }
    statements.append(
        CypherStatement(
            description=f"Upsert Repository root node ({cfg.repo_name})",
            category="nodes",
            query=(
                "MERGE (r:Repository {id: $id})\n"
                "SET r.name = $name,\n"
                "    r.file_count = $file_count,\n"
                "    r.entity_count = $entity_count,\n"
                "    r.chunk_count = $chunk_count,\n"
                "    r.edge_count = $edge_count"
            ),
            parameters=repo_params,
        )
    )

    # 2. Upsert Module nodes and link (:Repository)-[:HAS_MODULE]->(:Module)
    module_rows: List[Dict[str, Any]] = []
    for m in index.modules:
        module_rows.append(
            {
                "id": m.id,
                "repo_id": cfg.repo_id,
                "file_path": m.file_path,
                "module_name": m.module_name,
                "language": m.language,
                "line_count": m.line_count,
                "content_hash": m.content_hash,
                "status": m.status,
                "error": m.error,
                "docstring": m.docstring,
            }
        )
    for batch in _chunked_batches(module_rows, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Upsert Module nodes and (:Repository)-[:HAS_MODULE]->(:Module) edges",
                category="nodes",
                query=(
                    "UNWIND $rows AS row\n"
                    "MERGE (m:Module {id: row.id})\n"
                    "SET m.file_path = row.file_path,\n"
                    "    m.module_name = row.module_name,\n"
                    "    m.language = row.language,\n"
                    "    m.line_count = row.line_count,\n"
                    "    m.content_hash = row.content_hash,\n"
                    "    m.status = row.status,\n"
                    "    m.error = row.error,\n"
                    "    m.docstring = row.docstring\n"
                    "WITH m, row\n"
                    "MATCH (r:Repository {id: row.repo_id})\n"
                    "MERGE (r)-[:HAS_MODULE]->(m)"
                ),
                parameters={"rows": batch},
            )
        )

    # 3. Upsert Entity nodes grouped by EntityKind so each gets (:Entity:<SecondaryLabel>)
    entities_by_kind: Dict[EntityKind, List[Dict[str, Any]]] = collections.defaultdict(list)
    for e in index.entities:
        entities_by_kind[e.kind].append(
            {
                "id": e.id,
                "name": e.name,
                "local_qualname": e.local_qualname,
                "qualified_name": e.qualified_name,
                "kind": e.kind.value,
                "language": e.language,
                "file_path": e.file_path,
                "start_line": e.start_line,
                "end_line": e.end_line,
                "def_line": e.def_line,
                "header_end_line": e.header_end_line,
                "signature": e.signature,
                "decorators": list(e.decorators),
                "is_async": e.is_async,
                "docstring": e.docstring,
                "enclosing_class": e.enclosing_class,
                "enclosing_function": e.enclosing_function,
                "bases": list(e.bases),
                "calls": list(e.calls),
                "primary_chunk_id": e.primary_chunk_id,
                "chunk_ids": list(e.chunk_ids),
                "parent_entity_id": e.parent_entity_id,
            }
        )

    for kind, rows in entities_by_kind.items():
        sec_label = ENTITY_KIND_TO_LABEL.get(kind, "CodeEntity")
        for batch in _chunked_batches(rows, cfg.batch_size):
            statements.append(
                CypherStatement(
                    description=f"Upsert :Entity:{sec_label} nodes",
                    category="nodes",
                    query=(
                        f"UNWIND $rows AS row\n"
                        f"MERGE (e:Entity {{id: row.id}})\n"
                        f"SET e:{sec_label},\n"
                        f"    e.name = row.name,\n"
                        f"    e.local_qualname = row.local_qualname,\n"
                        f"    e.qualified_name = row.qualified_name,\n"
                        f"    e.kind = row.kind,\n"
                        f"    e.language = row.language,\n"
                        f"    e.file_path = row.file_path,\n"
                        f"    e.start_line = row.start_line,\n"
                        f"    e.end_line = row.end_line,\n"
                        f"    e.def_line = row.def_line,\n"
                        f"    e.header_end_line = row.header_end_line,\n"
                        f"    e.signature = row.signature,\n"
                        f"    e.decorators = row.decorators,\n"
                        f"    e.is_async = row.is_async,\n"
                        f"    e.docstring = row.docstring,\n"
                        f"    e.enclosing_class = row.enclosing_class,\n"
                        f"    e.enclosing_function = row.enclosing_function,\n"
                        f"    e.bases = row.bases,\n"
                        f"    e.calls = row.calls,\n"
                        f"    e.primary_chunk_id = row.primary_chunk_id,\n"
                        f"    e.chunk_ids = row.chunk_ids,\n"
                        f"    e.parent_entity_id = row.parent_entity_id"
                    ),
                    parameters={"rows": batch},
                )
            )

    # 4. Compute optional embeddings and upsert Chunk nodes
    all_chunks = index.chunks
    embeddings: Optional[List[List[float]]] = None
    if embedding_fn is not None and all_chunks:
        texts_to_embed = [c.render_for_llm() for c in all_chunks]
        embeddings = embedding_fn(texts_to_embed)

    chunk_rows: List[Dict[str, Any]] = []
    for idx_c, c in enumerate(all_chunks):
        row: Dict[str, Any] = {
            "id": c.id,
            "file_path": c.file_path,
            "language": c.metadata.language,
            "chunk_type": c.chunk_type.value,
            "strategy": c.metadata.strategy.value,
            "start_line": c.start_line,
            "end_line": c.end_line,
            "size": c.metadata.size,
            "size_unit": c.metadata.size_unit,
            "exceeds_limit": c.metadata.exceeds_limit,
            "parses_standalone": c.metadata.parses_standalone,
            "content_hash": c.metadata.content_hash,
            "qualified_name": c.qualified_name,
            "entity_id": c.entity_id,
            "signature": c.metadata.signature,
            "enclosing_class": c.metadata.enclosing_class,
            "enclosing_function": c.metadata.enclosing_function,
            "context_header": c.context_header,
            "text": c.text if cfg.include_source_text else "",
            "llm_text": c.render_for_llm() if cfg.include_llm_text else "",
        }
        if embeddings is not None and idx_c < len(embeddings):
            row["embedding"] = embeddings[idx_c]
        chunk_rows.append(row)

    for batch in _chunked_batches(chunk_rows, cfg.batch_size):
        has_emb = "embedding" in batch[0]
        emb_set = ",\n    c.embedding = row.embedding" if has_emb else ""
        statements.append(
            CypherStatement(
                description="Upsert :Chunk retrieval nodes with source text and LLM context headers",
                category="nodes",
                query=(
                    "UNWIND $rows AS row\n"
                    "MERGE (c:Chunk {id: row.id})\n"
                    "SET c.file_path = row.file_path,\n"
                    "    c.language = row.language,\n"
                    "    c.chunk_type = row.chunk_type,\n"
                    "    c.strategy = row.strategy,\n"
                    "    c.start_line = row.start_line,\n"
                    "    c.end_line = row.end_line,\n"
                    "    c.size = row.size,\n"
                    "    c.size_unit = row.size_unit,\n"
                    "    c.exceeds_limit = row.exceeds_limit,\n"
                    "    c.parses_standalone = row.parses_standalone,\n"
                    "    c.content_hash = row.content_hash,\n"
                    "    c.qualified_name = row.qualified_name,\n"
                    "    c.entity_id = row.entity_id,\n"
                    "    c.signature = row.signature,\n"
                    "    c.enclosing_class = row.enclosing_class,\n"
                    "    c.enclosing_function = row.enclosing_function,\n"
                    "    c.context_header = row.context_header,\n"
                    "    c.text = row.text,\n"
                    f"    c.llm_text = row.llm_text{emb_set}"
                ),
                parameters={"rows": batch},
            )
        )

    # 5. Structural Chunk Relationships:
    #    - (:Module)-[:HAS_CHUNK {order}]->(:Chunk)
    #    - (:Chunk)-[:NEXT_CHUNK]->(:Chunk)
    #    - (:Chunk)-[:PARENT_CHUNK]->(:Chunk)
    #    - (:Entity)-[:PRIMARY_CHUNK]->(:Chunk)
    #    - (:Entity)-[:HAS_CHUNK]->(:Chunk) and (:Chunk)-[:DEFINED_IN_ENTITY]->(:Entity)
    mod_chunk_rows: List[Dict[str, Any]] = []
    next_chunk_rows: List[Dict[str, Any]] = []
    parent_chunk_rows: List[Dict[str, Any]] = []
    primary_chunk_rows: List[Dict[str, Any]] = []
    entity_chunk_rows: List[Dict[str, Any]] = []

    for fi in index.files:
        for order_idx, ch in enumerate(fi.chunks):
            mod_chunk_rows.append({"module_id": fi.module.id, "chunk_id": ch.id, "order": order_idx})
            if order_idx + 1 < len(fi.chunks):
                next_chunk_rows.append({"chunk_id": ch.id, "next_id": fi.chunks[order_idx + 1].id})
            if ch.parent_id:
                parent_chunk_rows.append({"child_id": ch.id, "parent_id": ch.parent_id})

    for e in index.entities:
        if e.primary_chunk_id:
            primary_chunk_rows.append({"entity_id": e.id, "chunk_id": e.primary_chunk_id})
        for cid in e.chunk_ids:
            entity_chunk_rows.append({"entity_id": e.id, "chunk_id": cid})

    for batch in _chunked_batches(mod_chunk_rows, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link (:Module)-[:HAS_CHUNK {order}]->(:Chunk)",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (m:Module {id: row.module_id})\n"
                    "MATCH (c:Chunk {id: row.chunk_id})\n"
                    "MERGE (m)-[rel:HAS_CHUNK]->(c)\n"
                    "SET rel.order = row.order"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(next_chunk_rows, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link sequential (:Chunk)-[:NEXT_CHUNK]->(:Chunk) for context window expansion",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (c1:Chunk {id: row.chunk_id})\n"
                    "MATCH (c2:Chunk {id: row.next_id})\n"
                    "MERGE (c1)-[:NEXT_CHUNK]->(c2)"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(parent_chunk_rows, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link hierarchical (:Chunk)-[:PARENT_CHUNK]->(:Chunk) for split definitions",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (child:Chunk {id: row.child_id})\n"
                    "MATCH (parent:Chunk {id: row.parent_id})\n"
                    "MERGE (child)-[:PARENT_CHUNK]->(parent)"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(primary_chunk_rows, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link (:Entity)-[:PRIMARY_CHUNK]->(:Chunk)",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (e:Entity {id: row.entity_id})\n"
                    "MATCH (c:Chunk {id: row.chunk_id})\n"
                    "MERGE (e)-[:PRIMARY_CHUNK]->(c)"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(entity_chunk_rows, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link (:Entity)-[:HAS_CHUNK]->(:Chunk) and (:Chunk)-[:DEFINED_IN_ENTITY]->(:Entity)",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (e:Entity {id: row.entity_id})\n"
                    "MATCH (c:Chunk {id: row.chunk_id})\n"
                    "MERGE (e)-[:HAS_CHUNK]->(c)\n"
                    "MERGE (c)-[:DEFINED_IN_ENTITY]->(e)"
                ),
                parameters={"rows": batch},
            )
        )

    # 6. Semantic Graph RAG Edges:
    #    Partition index.edges into resolved internal edges vs ExternalSymbol edges
    module_ids: Set[str] = {m.id for m in index.modules}
    entity_ids: Set[str] = {e.id for e in index.entities}

    mod_defines_entity: List[Dict[str, Any]] = []
    entity_contains_entity: List[Dict[str, Any]] = []
    internal_calls: List[Dict[str, Any]] = []
    external_calls: List[Dict[str, Any]] = []
    internal_inherits: List[Dict[str, Any]] = []
    external_inherits: List[Dict[str, Any]] = []
    internal_imports_mod: List[Dict[str, Any]] = []
    internal_imports_ent: List[Dict[str, Any]] = []
    external_imports: List[Dict[str, Any]] = []
    external_symbols: Dict[str, str] = {}

    for edge in index.edges:
        row_base = {
            "source_id": edge.source_id,
            "target_id": edge.target_id,
            "target_name": edge.target_name,
            "file_path": edge.file_path,
            "line": edge.line,
        }
        if edge.kind == "contains" and edge.target_id:
            if edge.source_id in module_ids:
                mod_defines_entity.append(row_base)
            else:
                entity_contains_entity.append(row_base)
        elif edge.kind == "calls":
            if edge.target_id and edge.target_id in entity_ids:
                internal_calls.append(row_base)
            else:
                external_symbols.setdefault(edge.target_name, "external_callable")
                external_calls.append(row_base)
        elif edge.kind == "inherits":
            if edge.target_id and edge.target_id in entity_ids:
                internal_inherits.append(row_base)
            else:
                external_symbols.setdefault(edge.target_name, "external_type")
                external_inherits.append(row_base)
        elif edge.kind == "imports":
            if edge.target_id and edge.target_id in module_ids:
                internal_imports_mod.append(row_base)
            elif edge.target_id and edge.target_id in entity_ids:
                internal_imports_ent.append(row_base)
            else:
                external_symbols.setdefault(edge.target_name, "external_module")
                external_imports.append(row_base)

    # Upsert ExternalSymbol nodes first if any exist
    ext_rows = [{"name": name, "kind": kind} for name, kind in sorted(external_symbols.items())]
    for batch in _chunked_batches(ext_rows, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Upsert :ExternalSymbol nodes for third-party libraries and unresolved references",
                category="nodes",
                query=(
                    "UNWIND $rows AS row\n"
                    "MERGE (x:ExternalSymbol {name: row.name})\n"
                    "SET x.kind = row.kind"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(mod_defines_entity, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link (:Module)-[:DEFINES {line}]->(:Entity)",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (m:Module {id: row.source_id})\n"
                    "MATCH (e:Entity {id: row.target_id})\n"
                    "MERGE (m)-[rel:DEFINES]->(e)\n"
                    "SET rel.line = row.line"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(entity_contains_entity, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link (:Entity)-[:CONTAINS {line}]->(:Entity) for methods and nested definitions",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (parent:Entity {id: row.source_id})\n"
                    "MATCH (child:Entity {id: row.target_id})\n"
                    "MERGE (parent)-[rel:CONTAINS]->(child)\n"
                    "SET rel.line = row.line"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(internal_calls, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link resolved internal (:Entity)-[:CALLS]->(:Entity)",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (caller:Entity {id: row.source_id})\n"
                    "MATCH (callee:Entity {id: row.target_id})\n"
                    "MERGE (caller)-[rel:CALLS {raw_target: row.target_name}]->(callee)\n"
                    "SET rel.line = row.line, rel.file_path = row.file_path"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(external_calls, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link outbound (:Entity)-[:CALLS_EXTERNAL]->(:ExternalSymbol)",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (caller:Entity {id: row.source_id})\n"
                    "MATCH (ext:ExternalSymbol {name: row.target_name})\n"
                    "MERGE (caller)-[rel:CALLS_EXTERNAL]->(ext)\n"
                    "SET rel.line = row.line, rel.file_path = row.file_path"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(internal_inherits, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link resolved internal (:Entity)-[:INHERITS]->(:Entity)",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (sub:Entity {id: row.source_id})\n"
                    "MATCH (base:Entity {id: row.target_id})\n"
                    "MERGE (sub)-[rel:INHERITS]->(base)\n"
                    "SET rel.line = row.line, rel.raw_target = row.target_name"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(external_inherits, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link (:Entity)-[:INHERITS_EXTERNAL]->(:ExternalSymbol)",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (sub:Entity {id: row.source_id})\n"
                    "MATCH (ext:ExternalSymbol {name: row.target_name})\n"
                    "MERGE (sub)-[rel:INHERITS_EXTERNAL]->(ext)\n"
                    "SET rel.line = row.line"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(internal_imports_mod, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link resolved (:Module)-[:IMPORTS]->(:Module)",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (src {id: row.source_id})\n"
                    "MATCH (dst:Module {id: row.target_id})\n"
                    "MERGE (src)-[rel:IMPORTS]->(dst)\n"
                    "SET rel.line = row.line, rel.raw_target = row.target_name"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(internal_imports_ent, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link resolved (:Module)-[:IMPORTS]->(:Entity)",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (src {id: row.source_id})\n"
                    "MATCH (dst:Entity {id: row.target_id})\n"
                    "MERGE (src)-[rel:IMPORTS]->(dst)\n"
                    "SET rel.line = row.line, rel.raw_target = row.target_name"
                ),
                parameters={"rows": batch},
            )
        )

    for batch in _chunked_batches(external_imports, cfg.batch_size):
        statements.append(
            CypherStatement(
                description="Link (:Module)-[:IMPORTS_EXTERNAL]->(:ExternalSymbol)",
                category="edges",
                query=(
                    "UNWIND $rows AS row\n"
                    "MATCH (src {id: row.source_id})\n"
                    "MATCH (ext:ExternalSymbol {name: row.target_name})\n"
                    "MERGE (src)-[rel:IMPORTS_EXTERNAL]->(ext)\n"
                    "SET rel.line = row.line"
                ),
                parameters={"rows": batch},
            )
        )

    total_rels = (
        len(module_rows)
        + len(mod_chunk_rows)
        + len(next_chunk_rows)
        + len(parent_chunk_rows)
        + len(primary_chunk_rows)
        + len(entity_chunk_rows) * 2
        + len(mod_defines_entity)
        + len(entity_contains_entity)
        + len(internal_calls)
        + len(external_calls)
        + len(internal_inherits)
        + len(external_inherits)
        + len(internal_imports_mod)
        + len(internal_imports_ent)
        + len(external_imports)
    )

    stats = {
        "modules": len(module_rows),
        "entities": len(index.entities),
        "chunks": len(all_chunks),
        "external_symbols": len(ext_rows),
        "internal_calls": len(internal_calls),
        "external_calls": len(external_calls),
        "inheritance_edges": len(internal_inherits) + len(external_inherits),
        "import_edges": len(internal_imports_mod) + len(internal_imports_ent) + len(external_imports),
        "next_chunk_Chains": len(next_chunk_rows),
        "relationships": total_rels,
    }
    return CypherIngestionPlan(config=cfg, statements=statements, stats=stats)


def generate_delete_file_cypher(file_paths: Sequence[str]) -> CypherStatement:
    """Generate a Cypher statement to cleanly remove outdated subgraphs for modified/deleted files."""
    return CypherStatement(
        description=f"Remove existing Module, Entity, and Chunk nodes for {len(file_paths)} modified/deleted file(s)",
        category="cleanup",
        query=(
            "UNWIND $file_paths AS fp\n"
            "OPTIONAL MATCH (c:Chunk {file_path: fp})\n"
            "DETACH DELETE c\n"
            "WITH fp\n"
            "OPTIONAL MATCH (e:Entity {file_path: fp})\n"
            "DETACH DELETE e\n"
            "WITH fp\n"
            "OPTIONAL MATCH (m:Module {file_path: fp})\n"
            "DETACH DELETE m"
        ),
        parameters={"file_paths": list(file_paths)},
    )


def _format_cypher_value(val: Any) -> str:
    """Format a Python value as a safe Cypher literal for standalone `.cypher` scripts."""
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        escaped = (
            val.replace("\\", "\\\\")
            .replace("'", "\\'")
            .replace("\r", "\\r")
            .replace("\n", "\\n")
            .replace("\t", "\\t")
        )
        return f"'{escaped}'"
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_format_cypher_value(v) for v in val) + "]"
    if isinstance(val, dict):
        pairs = []
        for k, v in val.items():
            safe_k = k if k.isidentifier() else f"`{k}`"
            pairs.append(f"{safe_k}: {_format_cypher_value(v)}")
        return "{" + ", ".join(pairs) + "}"
    return _format_cypher_value(str(val))


def _inline_cypher_parameters(query: str, params: Dict[str, Any]) -> str:
    """Replace `$param` placeholders with formatted Cypher literals for `.cypher` script export."""
    if not params:
        return query
    out = query
    # Sort keys longest-first so `$id` doesn't partially replace `$id_list`
    for key in sorted(params.keys(), key=len, reverse=True):
        placeholder = f"${key}"
        literal = _format_cypher_value(params[key])
        out = out.replace(placeholder, literal)
    return out


# ── Built-In In-Memory Property Graph Database (For Local Testing & CI) ──────

@dataclass
class GraphNode:
    id: str
    labels: Set[str]
    properties: Dict[str, Any]


@dataclass(frozen=True)
class GraphRelationship:
    source_id: str
    rel_type: str
    target_id: str
    properties: Dict[str, Any] = field(default_factory=dict)


class InMemoryGraphDB:
    """Lightweight in-memory Neo4j property graph emulator.

    Allows full execution, incremental update testing, integrity verification,
    and multi-hop Graph RAG traversal queries without requiring a live Neo4j daemon.
    """

    def __init__(self) -> None:
        self.nodes: Dict[str, GraphNode] = {}
        self.relationships: List[GraphRelationship] = []
        self._out_edges: Dict[str, List[GraphRelationship]] = collections.defaultdict(list)
        self._in_edges: Dict[str, List[GraphRelationship]] = collections.defaultdict(list)
        self.constraints_created: List[str] = []
        self.indexes_created: List[str] = []
        self.executed_statements: int = 0

    def upsert_node(self, node_id: str, labels: Iterable[str], properties: Dict[str, Any]) -> GraphNode:
        existing = self.nodes.get(node_id)
        if existing is None:
            node = GraphNode(id=node_id, labels=set(labels), properties=dict(properties))
            self.nodes[node_id] = node
            return node
        existing.labels.update(labels)
        existing.properties.update(properties)
        return existing

    def upsert_relationship(
        self, source_id: str, rel_type: str, target_id: str, properties: Optional[Dict[str, Any]] = None
    ) -> Optional[GraphRelationship]:
        if source_id not in self.nodes or target_id not in self.nodes:
            return None
        props = dict(properties or {})
        for idx, existing in enumerate(self._out_edges[source_id]):
            if existing.rel_type == rel_type and existing.target_id == target_id:
                existing.properties.update(props)
                return existing
        rel = GraphRelationship(source_id=source_id, rel_type=rel_type, target_id=target_id, properties=props)
        self.relationships.append(rel)
        self._out_edges[source_id].append(rel)
        self._in_edges[target_id].append(rel)
        return rel

    def delete_file_subgraphs(self, file_paths: Sequence[str]) -> int:
        """Delete all `:Module`, `:Entity`, and `:Chunk` nodes (and incident edges) for `file_paths`."""
        fp_set = set(file_paths)
        to_remove = {
            nid
            for nid, node in self.nodes.items()
            if node.properties.get("file_path") in fp_set
        }
        if not to_remove:
            return 0
        for nid in to_remove:
            self.nodes.pop(nid, None)
            self._out_edges.pop(nid, None)
            self._in_edges.pop(nid, None)
        self.relationships = [
            r for r in self.relationships if r.source_id not in to_remove and r.target_id not in to_remove
        ]
        for nid in list(self._out_edges.keys()):
            self._out_edges[nid] = [r for r in self._out_edges[nid] if r.target_id not in to_remove]
        for nid in list(self._in_edges.keys()):
            self._in_edges[nid] = [r for r in self._in_edges[nid] if r.source_id not in to_remove]
        return len(to_remove)

    def get_module_hashes(self) -> Dict[str, str]:
        """Return `{file_path: content_hash}` for all currently stored `:Module` nodes."""
        out: Dict[str, str] = {}
        for node in self.nodes.values():
            if "Module" in node.labels:
                fp = node.properties.get("file_path")
                ch = node.properties.get("content_hash")
                if fp and ch:
                    out[fp] = ch
        return out

    def execute_plan(self, plan: CypherIngestionPlan) -> None:
        """Execute a `CypherIngestionPlan` into this in-memory property graph."""
        for stmt in plan.statements:
            self.execute_statement(stmt)

    def execute_statement(self, stmt: CypherStatement) -> None:
        self.executed_statements += 1
        q = stmt.query.strip()
        params = stmt.parameters

        if stmt.category == "schema":
            if "CONSTRAINT" in q:
                self.constraints_created.append(q.splitlines()[0])
            elif "INDEX" in q:
                self.indexes_created.append(q.splitlines()[0])
            return

        if stmt.category == "cleanup":
            fps = params.get("file_paths", [])
            self.delete_file_subgraphs(fps)
            return

        if "MERGE (r:Repository" in q:
            self.upsert_node(params["id"], ["Repository"], params)
            return

        rows: List[Dict[str, Any]] = params.get("rows", [])
        if not rows:
            return

        if "MERGE (m:Module" in q:
            for row in rows:
                props = {k: v for k, v in row.items() if k != "repo_id"}
                self.upsert_node(row["id"], ["Module"], props)
                self.upsert_relationship(row["repo_id"], "HAS_MODULE", row["id"])
        elif "MERGE (e:Entity" in q:
            # Extract secondary label from `SET e:<Label>,`
            sec_label = "CodeEntity"
            for line in q.splitlines():
                line_s = line.strip()
                if line_s.startswith("SET e:") and "," in line_s:
                    sec_label = line_s.split("SET e:", 1)[1].split(",", 1)[0].strip()
                    break
            for row in rows:
                self.upsert_node(row["id"], ["Entity", sec_label], row)
        elif "MERGE (c:Chunk" in q:
            for row in rows:
                self.upsert_node(row["id"], ["Chunk"], row)
        elif "MERGE (x:ExternalSymbol" in q:
            for row in rows:
                ext_id = f"ext::{row['name']}"
                self.upsert_node(ext_id, ["ExternalSymbol"], row)
        elif "MERGE (m)-[rel:HAS_CHUNK]->(c)" in q:
            for row in rows:
                self.upsert_relationship(row["module_id"], "HAS_CHUNK", row["chunk_id"], {"order": row["order"]})
        elif "MERGE (c1)-[:NEXT_CHUNK]->(c2)" in q:
            for row in rows:
                self.upsert_relationship(row["chunk_id"], "NEXT_CHUNK", row["next_id"])
        elif "MERGE (child)-[:PARENT_CHUNK]->(parent)" in q:
            for row in rows:
                self.upsert_relationship(row["child_id"], "PARENT_CHUNK", row["parent_id"])
        elif "MERGE (e)-[:PRIMARY_CHUNK]->(c)" in q:
            for row in rows:
                self.upsert_relationship(row["entity_id"], "PRIMARY_CHUNK", row["chunk_id"])
        elif "MERGE (c)-[:DEFINED_IN_ENTITY]->(e)" in q:
            for row in rows:
                self.upsert_relationship(row["entity_id"], "HAS_CHUNK", row["chunk_id"])
                self.upsert_relationship(row["chunk_id"], "DEFINED_IN_ENTITY", row["entity_id"])
        elif "MERGE (m)-[rel:DEFINES]->(e)" in q:
            for row in rows:
                self.upsert_relationship(row["source_id"], "DEFINES", row["target_id"], {"line": row["line"]})
        elif "MERGE (parent)-[rel:CONTAINS]->(child)" in q:
            for row in rows:
                self.upsert_relationship(row["source_id"], "CONTAINS", row["target_id"], {"line": row["line"]})
        elif "MERGE (caller)-[rel:CALLS " in q:
            for row in rows:
                self.upsert_relationship(
                    row["source_id"],
                    "CALLS",
                    row["target_id"],
                    {"line": row["line"], "raw_target": row["target_name"], "file_path": row["file_path"]},
                )
        elif "MERGE (caller)-[rel:CALLS_EXTERNAL]->(ext)" in q:
            for row in rows:
                self.upsert_relationship(
                    row["source_id"],
                    "CALLS_EXTERNAL",
                    f"ext::{row['target_name']}",
                    {"line": row["line"], "file_path": row["file_path"]},
                )
        elif "MERGE (sub)-[rel:INHERITS]->(base)" in q:
            for row in rows:
                self.upsert_relationship(
                    row["source_id"],
                    "INHERITS",
                    row["target_id"],
                    {"line": row["line"], "raw_target": row["target_name"]},
                )
        elif "MERGE (sub)-[rel:INHERITS_EXTERNAL]->(ext)" in q:
            for row in rows:
                self.upsert_relationship(
                    row["source_id"],
                    "INHERITS_EXTERNAL",
                    f"ext::{row['target_name']}",
                    {"line": row["line"]},
                )
        elif "MERGE (src)-[rel:IMPORTS]->(dst)" in q:
            for row in rows:
                self.upsert_relationship(
                    row["source_id"],
                    "IMPORTS",
                    row["target_id"],
                    {"line": row["line"], "raw_target": row["target_name"]},
                )
        elif "MERGE (src)-[rel:IMPORTS_EXTERNAL]->(ext)" in q:
            for row in rows:
                self.upsert_relationship(
                    row["source_id"],
                    "IMPORTS_EXTERNAL",
                    f"ext::{row['target_name']}",
                    {"line": row["line"]},
                )

    # ── Retrieval-Readiness Inspection & Graph Traversal Queries ─────────────

    def count_nodes_by_label(self) -> Dict[str, int]:
        counts: Counter = Counter()
        for node in self.nodes.values():
            for lbl in node.labels:
                counts[lbl] += 1
        return dict(sorted(counts.items()))

    def count_relationships_by_type(self) -> Dict[str, int]:
        return dict(sorted(Counter(r.rel_type for r in self.relationships).items()))

    def get_callers(self, entity_id: str) -> List[GraphNode]:
        """Return all internal `:Entity` nodes that call `entity_id` (`(caller)-[:CALLS]->(entity)`)."""
        return [
            self.nodes[r.source_id]
            for r in self._in_edges.get(entity_id, [])
            if r.rel_type == "CALLS" and r.source_id in self.nodes
        ]

    def get_callees(self, entity_id: str, include_external: bool = False) -> List[GraphNode]:
        """Return all `:Entity` (and optionally `:ExternalSymbol`) nodes called by `entity_id`."""
        allowed = {"CALLS", "CALLS_EXTERNAL"} if include_external else {"CALLS"}
        return [
            self.nodes[r.target_id]
            for r in self._out_edges.get(entity_id, [])
            if r.rel_type in allowed and r.target_id in self.nodes
        ]

    def get_subclasses(self, entity_id: str) -> List[GraphNode]:
        """Return all `:Entity` nodes that inherit from or implement `entity_id`."""
        return [
            self.nodes[r.source_id]
            for r in self._in_edges.get(entity_id, [])
            if r.rel_type == "INHERITS" and r.source_id in self.nodes
        ]

    def get_chunk_context_window(self, chunk_id: str, window: int = 1) -> Dict[str, Any]:
        """Fetch a chunk along with its `PREV/NEXT_CHUNK` neighbors, parent header, and owning entity graph context."""
        chunk_node = self.nodes.get(chunk_id)
        if chunk_node is None:
            raise KeyError(f"Chunk not found: {chunk_id}")

        # Walk backward and forward along NEXT_CHUNK up to `window` hops
        prev_chunks: List[GraphNode] = []
        cur = chunk_id
        for _ in range(window):
            prev_edges = [r for r in self._in_edges.get(cur, []) if r.rel_type == "NEXT_CHUNK"]
            if not prev_edges:
                break
            prev_id = prev_edges[0].source_id
            prev_chunks.insert(0, self.nodes[prev_id])
            cur = prev_id

        next_chunks: List[GraphNode] = []
        cur = chunk_id
        for _ in range(window):
            nxt_edges = [r for r in self._out_edges.get(cur, []) if r.rel_type == "NEXT_CHUNK"]
            if not nxt_edges:
                break
            nxt_id = nxt_edges[0].target_id
            next_chunks.append(self.nodes[nxt_id])
            cur = nxt_id

        parent_headers = [
            self.nodes[r.target_id]
            for r in self._out_edges.get(chunk_id, [])
            if r.rel_type == "PARENT_CHUNK" and r.target_id in self.nodes
        ]
        owning_entities = [
            self.nodes[r.target_id]
            for r in self._out_edges.get(chunk_id, [])
            if r.rel_type == "DEFINED_IN_ENTITY" and r.target_id in self.nodes
        ]

        callers: List[str] = []
        callees: List[str] = []
        for ent in owning_entities:
            callers.extend(n.id for n in self.get_callers(ent.id))
            callees.extend(n.properties.get("qualified_name") or n.properties.get("name", n.id) for n in self.get_callees(ent.id, include_external=True))

        return {
            "chunk": chunk_node.properties,
            "previous_chunks": [n.id for n in prev_chunks],
            "next_chunks": [n.id for n in next_chunks],
            "parent_header_chunks": [n.id for n in parent_headers],
            "owning_entities": [n.id for n in owning_entities],
            "callers": callers,
            "callees": callees,
        }

    def verify_integrity(self) -> Dict[str, Any]:
        """Verify graph invariants required for Phase 3 (Retrieval)."""
        dangling_edges = [
            r for r in self.relationships if r.source_id not in self.nodes or r.target_id not in self.nodes
        ]
        chunks_without_module = []
        for nid, node in self.nodes.items():
            if "Chunk" in node.labels:
                has_mod = any(r.rel_type == "HAS_CHUNK" and "Module" in self.nodes[r.source_id].labels for r in self._in_edges.get(nid, []))
                if not has_mod:
                    chunks_without_module.append(nid)

        entities_without_primary = [
            nid
            for nid, node in self.nodes.items()
            if "Entity" in node.labels
            and not any(r.rel_type == "PRIMARY_CHUNK" for r in self._out_edges.get(nid, []))
        ]
        ok = not dangling_edges and not chunks_without_module and not entities_without_primary
        return {
            "ok": ok,
            "total_nodes": len(self.nodes),
            "total_relationships": len(self.relationships),
            "dangling_edges": len(dangling_edges),
            "chunks_without_module": len(chunks_without_module),
            "entities_without_primary_chunk": len(entities_without_primary),
            "nodes_by_label": self.count_nodes_by_label(),
            "relationships_by_type": self.count_relationships_by_type(),
        }

    def pretty_report(self) -> str:
        """Human-readable report of the populated Neo4j graph database."""
        verdict = self.verify_integrity()
        status = "READY FOR RETRIEVAL (OK)" if verdict["ok"] else "INTEGRITY ISSUES FOUND"
        lines = [
            "╔════════════════════════════════════════════════════════════════════════════╗",
            f"║ Neo4j Property Graph Database Status : {status:<35} ║",
            "╚════════════════════════════════════════════════════════════════════════════╝",
            f"  Total Graph Nodes         : {verdict['total_nodes']}",
            f"  Total Graph Relationships : {verdict['total_relationships']}",
            f"  Constraints Active        : {len(self.constraints_created)}",
            f"  Indexes Active            : {len(self.indexes_created)}",
            "  Nodes by Label            :",
        ]
        for lbl, cnt in verdict["nodes_by_label"].items():
            lines.append(f"    • :{lbl:<20} : {cnt}")
        lines.append("  Relationships by Type     :")
        for rtype, cnt in verdict["relationships_by_type"].items():
            lines.append(f"    • [:{rtype:<18}] : {cnt}")
        return "\n".join(lines)


# ── Unified Neo4j Ingestor (Works with Live Neo4j Driver or InMemoryGraphDB) ─

@dataclass
class IngestionResult:
    """Outcome of ingesting a `RepositoryIndex` into Neo4j."""

    repo_id: str
    statements_executed: int
    files_ingested: int
    files_skipped_unchanged: int
    files_deleted_or_updated: int
    plan: CypherIngestionPlan
    integrity: Optional[Dict[str, Any]] = None

    def pretty(self) -> str:
        lines = [
            f"Neo4j Ingestion Complete ({self.repo_id})",
            f"  Cypher Batches Executed  : {self.statements_executed}",
            f"  Files Ingested           : {self.files_ingested}",
            f"  Files Skipped (Unchanged): {self.files_skipped_unchanged}",
            f"  Files Updated/Pruned     : {self.files_deleted_or_updated}",
        ]
        if self.integrity:
            lines.append(
                f"  Graph Integrity Check    : {'PASSED' if self.integrity['ok'] else 'FAILED'} "
                f"({self.integrity['total_nodes']} nodes, {self.integrity['total_relationships']} edges)"
            )
        return "\n".join(lines)


class Neo4jIngestor:
    """High-level Neo4j ingestion controller supporting both live Bolt/Aura drivers and `InMemoryGraphDB`.

    Example with a live Neo4j 5 server (`pip install neo4j`):
        ingestor = Neo4jIngestor.from_uri(
            "bolt://localhost:7687",
            auth=("neo4j", "password"),
            config=Neo4jConfig(repo_name="my_project"),
        )
        result = ingestor.ingest(repo_index, incremental=True)
        ingestor.close()

    Example with the built-in in-memory database (no server required):
        ingestor = Neo4jIngestor.in_memory(Neo4jConfig(repo_name="my_project"))
        result = ingestor.ingest(repo_index)
        print(ingestor.memory_db.pretty_report())
    """

    def __init__(
        self,
        config: Optional[Neo4jConfig] = None,
        driver: Any = None,
        memory_db: Optional[InMemoryGraphDB] = None,
    ) -> None:
        if driver is None and memory_db is None:
            memory_db = InMemoryGraphDB()
        self.config = config or Neo4jConfig()
        self.driver = driver
        self.memory_db = memory_db

    @classmethod
    def in_memory(cls, config: Optional[Neo4jConfig] = None) -> "Neo4jIngestor":
        """Create an ingestor backed by `InMemoryGraphDB` for local testing and verification."""
        return cls(config=config, memory_db=InMemoryGraphDB())

    @classmethod
    def from_uri(
        cls,
        uri: str,
        auth: Tuple[str, str],
        config: Optional[Neo4jConfig] = None,
        **driver_kwargs: Any,
    ) -> "Neo4jIngestor":
        """Connect to a live Neo4j instance via the official `neo4j` Python driver."""
        try:
            from neo4j import GraphDatabase  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The 'neo4j' Python package is required for live Bolt/Aura connections. "
                "Install it with `pip install neo4j`, or use `Neo4jIngestor.in_memory()` / "
                "`build_cypher_plan(index).save_cypher_script('repo.cypher')`."
            ) from exc
        driver = GraphDatabase.driver(uri, auth=auth, **driver_kwargs)
        return cls(config=config, driver=driver)

    def close(self) -> None:
        if self.driver is not None and hasattr(self.driver, "close"):
            self.driver.close()

    def get_existing_module_hashes(self) -> Dict[str, str]:
        """Fetch `{file_path: content_hash}` for all modules already in Neo4j for this repository."""
        if self.memory_db is not None:
            return self.memory_db.get_module_hashes()
        query = (
            "MATCH (:Repository {id: $repo_id})-[:HAS_MODULE]->(m:Module) "
            "RETURN m.file_path AS file_path, m.content_hash AS content_hash"
        )
        rows = self._run_driver_read(query, {"repo_id": self.config.repo_id})
        return {r["file_path"]: r["content_hash"] for r in rows if r.get("file_path")}

    def ingest(
        self,
        index: RepositoryIndex,
        embedding_fn: Optional[EmbeddingFn] = None,
        incremental: bool = True,
    ) -> IngestionResult:
        """Ingest a `RepositoryIndex` into Neo4j (idempotent, with optional incremental diffing)."""
        existing_hashes = self.get_existing_module_hashes() if incremental else {}
        current_paths = {fi.module.file_path for fi in index.files}

        # Identify deleted files and modified files
        deleted_paths = [fp for fp in existing_hashes if fp not in current_paths]
        modified_paths = [
            fi.module.file_path
            for fi in index.files
            if fi.module.file_path in existing_hashes
            and existing_hashes[fi.module.file_path] != fi.module.content_hash
        ]
        unchanged_paths = {
            fi.module.file_path
            for fi in index.files
            if fi.module.file_path in existing_hashes
            and existing_hashes[fi.module.file_path] == fi.module.content_hash
        }

        paths_to_prune = sorted(set(deleted_paths + modified_paths))
        cleanup_stmts: List[CypherStatement] = []
        if paths_to_prune:
            cleanup_stmts.append(generate_delete_file_cypher(paths_to_prune))

        # Filter index to changed/new files if incremental, while keeping cross-file edges
        if incremental and unchanged_paths:
            changed_files = [fi for fi in index.files if fi.module.file_path not in unchanged_paths]
            changed_edges = [e for e in index.edges if e.file_path not in unchanged_paths]
            working_index = RepositoryIndex(files=changed_files, issues=index.issues, edges=changed_edges)
        else:
            working_index = index

        plan = build_cypher_plan(
            working_index,
            config=self.config,
            embedding_fn=embedding_fn,
            include_schema=(not existing_hashes),
        )
        if cleanup_stmts:
            plan.statements = cleanup_stmts + plan.statements

        # Update Repository totals to reflect the full repository index
        for stmt in plan.statements:
            if "MERGE (r:Repository" in stmt.query:
                stmt.parameters["file_count"] = len(index.files)
                stmt.parameters["entity_count"] = len(index.entities)
                stmt.parameters["chunk_count"] = len(index.chunks)
                stmt.parameters["edge_count"] = len(index.edges)

        for stmt in plan.statements:
            self._execute_statement(stmt)

        integrity = self.memory_db.verify_integrity() if self.memory_db is not None else None
        return IngestionResult(
            repo_id=self.config.repo_id,
            statements_executed=len(plan.statements),
            files_ingested=len(working_index.files),
            files_skipped_unchanged=len(unchanged_paths),
            files_deleted_or_updated=len(paths_to_prune),
            plan=plan,
            integrity=integrity,
        )

    def _execute_statement(self, stmt: CypherStatement) -> None:
        if self.memory_db is not None:
            self.memory_db.execute_statement(stmt)
            return
        if hasattr(self.driver, "execute_query"):
            self.driver.execute_query(stmt.query, parameters_=stmt.parameters, database_=self.config.database)
        else:
            with self.driver.session(database=self.config.database) as session:
                session.run(stmt.query, stmt.parameters)

    def _run_driver_read(self, query: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        if hasattr(self.driver, "execute_query"):
            records, _, _ = self.driver.execute_query(query, parameters_=params, database_=self.config.database)
            return [dict(r) for r in records]
        with self.driver.session(database=self.config.database) as session:
            result = session.run(query, params)
            return [dict(r) for r in result]
