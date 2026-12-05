"""Source-code chunk retriever mapping graph entities and modules to exact source slices.

Supports three storage mechanisms in priority order:
1. An in-memory ``RepositoryIndex`` or ``chunk_map`` (from ``code_indexer``).
2. ``:Chunk`` nodes stored inside ``InMemoryGraphDB`` or Neo4j (`FETCH_CHUNKS_BY_IDS`).
3. Direct filesystem line-range slicing under ``repo_root`` (with optional SHA-256
   content-hash verification to detect stale graph references).

Guarantees:
- Never fabricates source code when a chunk or file is missing or stale.
- Supports entities spanning multiple chunks (`@header.1`, `@body.1`, child methods).
- Deduplicates snippets by stable `chunk_id` while preserving all linked `entity_ids`
  and `retrieval_reasons`.
"""
from __future__ import annotations

import hashlib
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set

from .cypher_templates import CYPHER_TEMPLATES, TemplateId
from .graph_retriever import GraphEntityHit, GraphModuleHit, GraphRetrievalResult
from .models import Chunk, RepositoryIndex
from .neo4j_ingestor import InMemoryGraphDB
from .parser import split_lines


@dataclass
class RetrievedCodeSnippet:
    """One deduplicated source-code chunk mapped from one or more graph entities."""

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
    signature: Optional[str] = None
    parent_chunk_id: Optional[str] = None
    parses_standalone: bool = True
    entity_ids: List[str] = field(default_factory=list)
    retrieval_reasons: List[str] = field(default_factory=list)
    min_hop_distance: int = 0
    is_seed_chunk: bool = False
    is_primary_chunk: bool = False
    relevance_score: float = 0.0

    @property
    def size_chars(self) -> int:
        return len(self.text)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CodeRetrievalResult:
    """Output of mapping a ``GraphRetrievalResult`` to concrete source-code chunks."""

    snippets: List[RetrievedCodeSnippet] = field(default_factory=list)
    missing_chunk_ids: List[str] = field(default_factory=list)
    stale_references: List[str] = field(default_factory=list)
    retrieval_time_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "snippets": [s.to_dict() for s in self.snippets],
            "missing_chunk_ids": list(self.missing_chunk_ids),
            "stale_references": list(self.stale_references),
            "retrieval_time_ms": round(self.retrieval_time_ms, 3),
        }


class CodeRetriever:
    """Retrieves exact source-code chunks for graph entities and modules."""

    def __init__(
        self,
        repository_index: Optional[RepositoryIndex] = None,
        chunk_map: Optional[Dict[str, Chunk]] = None,
        memory_db: Optional[InMemoryGraphDB] = None,
        driver: Any = None,
        database: str = "neo4j",
        repo_root: Optional[str] = None,
    ) -> None:
        self.repository_index = repository_index
        self.chunk_map: Dict[str, Chunk] = dict(chunk_map or (repository_index.chunk_map() if repository_index else {}))
        self.memory_db = memory_db
        self.driver = driver
        self.database = database
        self.repo_root = repo_root

    def retrieve_chunks(
        self,
        graph_result: GraphRetrievalResult,
        include_all_seed_chunks: bool = True,
        include_parent_headers: bool = True,
    ) -> CodeRetrievalResult:
        """Retrieve and deduplicate source chunks for all entities and modules in `graph_result`."""
        t0 = time.perf_counter()
        out = CodeRetrievalResult()

        # Map chunk_id -> metadata about which entities requested it and why
        requested: Dict[str, Dict[str, Any]] = {}
        ordered_chunk_ids: List[str] = []

        def _request_chunk(
            cid: str,
            entity_id: str,
            reason: str,
            hop: int,
            is_seed: bool,
            is_primary: bool,
        ) -> None:
            if not cid:
                return
            info = requested.get(cid)
            if info is None:
                requested[cid] = {
                    "entity_ids": [entity_id] if entity_id else [],
                    "reasons": [reason] if reason else [],
                    "min_hop": hop,
                    "is_seed": is_seed,
                    "is_primary": is_primary,
                }
                ordered_chunk_ids.append(cid)
            else:
                if entity_id and entity_id not in info["entity_ids"]:
                    info["entity_ids"].append(entity_id)
                if reason and reason not in info["reasons"]:
                    info["reasons"].append(reason)
                info["min_hop"] = min(info["min_hop"], hop)
                info["is_seed"] = info["is_seed"] or is_seed
                info["is_primary"] = info["is_primary"] or is_primary

        # 1. Collect chunk IDs for all matched entities
        for ent in graph_result.entities:
            is_seed = ent.role in ("seed", "secondary_seed")
            c_ids = list(ent.chunk_ids)
            if not c_ids and ent.primary_chunk_id:
                c_ids = [ent.primary_chunk_id]

            if not c_ids:
                # Entity has no chunk references recorded: try resolving via Neo4j/memory_db
                c_ids = self._lookup_entity_chunk_ids(ent.id)

            if not c_ids:
                out.missing_chunk_ids.append(f"{ent.id} (no linked chunks)")
                continue

            # For seed entities (or when include_all_seed_chunks=True), retrieve all chunks spanning the entity
            # For multi-hop neighbors, retrieve the primary chunk + up to 2 body chunks so oversized functions aren't cut off
            selected_cids = c_ids if (is_seed and include_all_seed_chunks) else c_ids[:2]
            for cid in selected_cids:
                is_prim = (cid == ent.primary_chunk_id) or (len(c_ids) == 1)
                reason = ent.retrieval_reason or f"Source for `{ent.qualified_name}` ({ent.role}, {ent.hop_distance} hops)"
                _request_chunk(cid, ent.id, reason, ent.hop_distance, is_seed, is_prim)

        # 2. Collect module-level code chunks when modules were returned (e.g. file_overview / imports)
        for mod in graph_result.modules:
            for cid in mod.chunk_ids[:3]:
                if "@code." in cid or cid not in requested:
                    _request_chunk(
                        cid,
                        mod.id,
                        f"Module chunk in `{mod.file_path}`",
                        1,
                        False,
                        "@code.1" in cid,
                    )

        # 3. Resolve requested chunk IDs from storage
        resolved_raw = self._fetch_raw_chunks(ordered_chunk_ids, out)

        # 4. Optionally pull in parent HEADER chunks (`@header.1`) for split body/method chunks
        if include_parent_headers:
            parent_ids_to_add: List[str] = []
            for cid in list(ordered_chunk_ids):
                raw_c = resolved_raw.get(cid)
                if raw_c and raw_c.get("parent_id"):
                    pid = raw_c["parent_id"]
                    if pid not in requested:
                        parent_ids_to_add.append(pid)
                        info = requested[cid]
                        _request_chunk(
                            pid,
                            info["entity_ids"][0] if info["entity_ids"] else "",
                            f"Parent header context for split chunk `{cid}`",
                            info["min_hop"],
                            info["is_seed"],
                            True,
                        )
            if parent_ids_to_add:
                extra_raw = self._fetch_raw_chunks(parent_ids_to_add, out)
                resolved_raw.update(extra_raw)

        # 5. Build RetrievedCodeSnippet records
        for cid in ordered_chunk_ids:
            raw_c = resolved_raw.get(cid)
            if raw_c is None:
                continue
            req = requested[cid]
            snippet = RetrievedCodeSnippet(
                chunk_id=cid,
                file_path=raw_c["file_path"],
                language=raw_c["language"],
                chunk_type=raw_c["chunk_type"],
                strategy=raw_c["strategy"],
                start_line=raw_c["start_line"],
                end_line=raw_c["end_line"],
                text=raw_c["text"],
                context_header=raw_c.get("context_header", ""),
                qualified_name=raw_c.get("qualified_name"),
                signature=raw_c.get("signature"),
                parent_chunk_id=raw_c.get("parent_id"),
                parses_standalone=bool(raw_c.get("parses_standalone", True)),
                entity_ids=req["entity_ids"],
                retrieval_reasons=req["reasons"],
                min_hop_distance=req["min_hop"],
                is_seed_chunk=req["is_seed"],
                is_primary_chunk=req["is_primary"],
            )
            out.snippets.append(snippet)

        out.retrieval_time_ms = (time.perf_counter() - t0) * 1000.0
        return out

    def _lookup_entity_chunk_ids(self, entity_id: str) -> List[str]:
        if self.memory_db is not None:
            return [
                r.target_id
                for r in self.memory_db._out_edges.get(entity_id, [])
                if r.rel_type == "HAS_CHUNK"
            ]
        if self.driver is not None:
            try:
                rows = self._driver_read(
                    CYPHER_TEMPLATES[TemplateId.FETCH_ENTITY_CHUNKS], {"entity_ids": [entity_id]}
                )
                return [r["chunk"]["id"] for r in rows if r.get("chunk") and r["chunk"].get("id")]
            except Exception:
                return []
        return []

    def _fetch_raw_chunks(
        self, chunk_ids: Sequence[str], out: CodeRetrievalResult
    ) -> Dict[str, Dict[str, Any]]:
        resolved: Dict[str, Dict[str, Any]] = {}
        unresolved_ids: List[str] = []

        # Tier 1: In-memory Chunk map (`RepositoryIndex.chunk_map()`)
        for cid in chunk_ids:
            ch = self.chunk_map.get(cid)
            if ch is not None and ch.text:
                resolved[cid] = {
                    "id": ch.id,
                    "file_path": ch.file_path,
                    "language": ch.metadata.language,
                    "chunk_type": ch.chunk_type.value,
                    "strategy": ch.metadata.strategy.value,
                    "start_line": ch.start_line,
                    "end_line": ch.end_line,
                    "text": ch.text,
                    "context_header": ch.context_header,
                    "qualified_name": ch.qualified_name,
                    "signature": ch.metadata.signature,
                    "parent_id": ch.parent_id,
                    "parses_standalone": ch.metadata.parses_standalone,
                    "content_hash": ch.metadata.content_hash,
                }
            else:
                unresolved_ids.append(cid)

        # Tier 2: InMemoryGraphDB `:Chunk` nodes
        if unresolved_ids and self.memory_db is not None:
            still_missing: List[str] = []
            for cid in unresolved_ids:
                node = self.memory_db.nodes.get(cid)
                if node is not None and "Chunk" in node.labels:
                    p = node.properties
                    parent_edges = [
                        r.target_id
                        for r in self.memory_db._out_edges.get(cid, [])
                        if r.rel_type == "PARENT_CHUNK"
                    ]
                    text = p.get("text") or ""
                    if not text and self.repo_root:
                        text = self._slice_disk_file(
                            p.get("file_path", ""),
                            int(p.get("start_line") or 1),
                            int(p.get("end_line") or 1),
                            p.get("content_hash"),
                            out,
                        )
                    if text:
                        resolved[cid] = {
                            "id": cid,
                            "file_path": p.get("file_path", ""),
                            "language": p.get("language", "python"),
                            "chunk_type": p.get("chunk_type", "function"),
                            "strategy": p.get("strategy", "complete_entity"),
                            "start_line": int(p.get("start_line") or 1),
                            "end_line": int(p.get("end_line") or 1),
                            "text": text,
                            "context_header": p.get("context_header", ""),
                            "qualified_name": p.get("qualified_name"),
                            "signature": p.get("signature"),
                            "parent_id": parent_edges[0] if parent_edges else None,
                            "parses_standalone": bool(p.get("parses_standalone", True)),
                            "content_hash": p.get("content_hash", ""),
                        }
                    else:
                        still_missing.append(cid)
                else:
                    still_missing.append(cid)
            unresolved_ids = still_missing

        # Tier 3: Live Neo4j driver `:Chunk` nodes
        if unresolved_ids and self.driver is not None:
            still_missing = []
            try:
                rows = self._driver_read(
                    CYPHER_TEMPLATES[TemplateId.FETCH_CHUNKS_BY_IDS], {"chunk_ids": list(unresolved_ids)}
                )
                by_cid = {r["chunk"]["id"]: r for r in rows if r.get("chunk") and r["chunk"].get("id")}
            except Exception:
                by_cid = {}

            for cid in unresolved_ids:
                row = by_cid.get(cid)
                if row is not None:
                    p = row["chunk"]
                    text = p.get("text") or ""
                    if not text and self.repo_root:
                        text = self._slice_disk_file(
                            p.get("file_path", ""),
                            int(p.get("start_line") or 1),
                            int(p.get("end_line") or 1),
                            p.get("content_hash"),
                            out,
                        )
                    if text:
                        resolved[cid] = {
                            "id": cid,
                            "file_path": p.get("file_path", ""),
                            "language": p.get("language", "python"),
                            "chunk_type": p.get("chunk_type", "function"),
                            "strategy": p.get("strategy", "complete_entity"),
                            "start_line": int(p.get("start_line") or 1),
                            "end_line": int(p.get("end_line") or 1),
                            "text": text,
                            "context_header": p.get("context_header", ""),
                            "qualified_name": p.get("qualified_name"),
                            "signature": p.get("signature"),
                            "parent_id": row.get("parent_id"),
                            "parses_standalone": bool(p.get("parses_standalone", True)),
                            "content_hash": p.get("content_hash", ""),
                        }
                    else:
                        still_missing.append(cid)
                else:
                    still_missing.append(cid)
            unresolved_ids = still_missing

        for cid in unresolved_ids:
            if cid not in out.missing_chunk_ids:
                out.missing_chunk_ids.append(cid)

        # Verify disk staleness if repo_root is provided
        if self.repo_root:
            for cid, data in list(resolved.items()):
                expected_hash = data.get("content_hash")
                if expected_hash:
                    disk_text = self._read_disk_slice(data["file_path"], data["start_line"], data["end_line"])
                    if disk_text is None:
                        out.stale_references.append(
                            f"{cid} (file {data['file_path']} missing or truncated below line {data['end_line']})"
                        )
                        resolved.pop(cid, None)
                    else:
                        actual_hash = hashlib.sha256(disk_text.encode("utf-8", "surrogatepass")).hexdigest()[:16]
                        if actual_hash != expected_hash and cid not in out.stale_references:
                            out.stale_references.append(
                                f"{cid} (expected hash {expected_hash}, disk hash {actual_hash})"
                            )

        return resolved

    def _read_disk_slice(self, rel_path: str, start_line: int, end_line: int) -> Optional[str]:
        if not self.repo_root or not rel_path:
            return None
        full = os.path.join(self.repo_root, *rel_path.split("/"))
        if not os.path.isfile(full):
            return None
        try:
            with open(full, "r", encoding="utf-8", newline="") as fh:
                lines = split_lines(fh.read())
            if start_line < 1 or end_line > len(lines):
                return None
            return "".join(lines[start_line - 1 : end_line])
        except OSError:
            return None

    def _slice_disk_file(
        self,
        rel_path: str,
        start_line: int,
        end_line: int,
        expected_hash: Optional[str],
        out: CodeRetrievalResult,
    ) -> str:
        sliced = self._read_disk_slice(rel_path, start_line, end_line)
        if sliced is None:
            out.stale_references.append(f"{rel_path}:L{start_line}-L{end_line} (file missing or out of range)")
            return ""
        if expected_hash:
            actual = hashlib.sha256(sliced.encode("utf-8", "surrogatepass")).hexdigest()[:16]
            if actual != expected_hash:
                out.stale_references.append(f"{rel_path}:L{start_line}-L{end_line} (stale content hash)")
        return sliced

    def _driver_read(self, cypher: str, parameters: Dict[str, Any]) -> List[Dict[str, Any]]:
        if hasattr(self.driver, "execute_query"):
            records, _, _ = self.driver.execute_query(cypher, parameters_=parameters, database_=self.database)
            return [dict(r) for r in records]
        with self.driver.session(database=self.database, default_access_mode="READ") as session:
            result = session.run(cypher, parameters)
            return [dict(r) for r in result]
