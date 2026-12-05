"""Graph retriever executing approved ``RetrievalPlan`` steps against Neo4j or ``InMemoryGraphDB``.

Returns normalized, driver-independent records (`GraphEntityHit`, `GraphModuleHit`,
`GraphEdgeHit`, `GraphPathHit`, `GraphRetrievalResult`) while preserving explicit
relationship types, directions, intermediate nodes, and multi-hop dependency paths.
"""
from __future__ import annotations

import collections
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .cypher_templates import TemplateId
from .neo4j_ingestor import GraphNode, GraphRelationship, InMemoryGraphDB
from .query_planner import PlannedQuery, RetrievalPlan
from .query_understanding import QueryIntent, QuerySpec, TraversalDirection


@dataclass
class GraphEntityHit:
    """Normalized code entity returned from the Neo4j property graph."""

    id: str
    name: str
    local_qualname: str
    qualified_name: str
    kind: str
    language: str
    file_path: str
    start_line: int
    end_line: int
    def_line: int
    header_end_line: int
    signature: str
    decorators: List[str] = field(default_factory=list)
    is_async: bool = False
    docstring: Optional[str] = None
    enclosing_class: Optional[str] = None
    enclosing_function: Optional[str] = None
    bases: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    primary_chunk_id: Optional[str] = None
    chunk_ids: List[str] = field(default_factory=list)
    role: str = "seed"             # "seed" | "secondary_seed" | "direct_neighbor" | "multi_hop" | "module_member" | "architecture_hub"
    hop_distance: int = 0
    retrieval_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GraphModuleHit:
    """Normalized module/file record returned from the graph."""

    id: str
    file_path: str
    module_name: str
    language: str
    line_count: int
    status: str = "ok"
    docstring: Optional[str] = None
    chunk_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GraphEdgeHit:
    """Normalized directed relationship returned from the graph."""

    source_id: str
    source_name: str
    rel_type: str
    target_id: str
    target_name: str
    line: int
    file_path: str
    is_external: bool = False
    hop: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def format_readable(self) -> str:
        ext_tag = " [external]" if self.is_external else ""
        return f"{self.source_name} --[{self.rel_type}]--> {self.target_name}{ext_tag} ({self.file_path}:L{self.line})"


@dataclass(frozen=True)
class GraphPathHit:
    """Normalized multi-hop dependency path preserving intermediate nodes and edge types."""

    node_ids: Tuple[str, ...]
    node_names: Tuple[str, ...]
    rel_types: Tuple[str, ...]
    hop_distance: int

    @property
    def summary(self) -> str:
        if not self.node_names:
            return ""
        parts = [self.node_names[0]]
        for idx, rel in enumerate(self.rel_types):
            nxt = self.node_names[idx + 1] if idx + 1 < len(self.node_names) else "?"
            parts.append(f"--[{rel}]--> {nxt}")
        return " ".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_ids": list(self.node_ids),
            "node_names": list(self.node_names),
            "rel_types": list(self.rel_types),
            "hop_distance": self.hop_distance,
            "summary": self.summary,
        }


@dataclass
class GraphRetrievalResult:
    """Complete, normalized output from executing a ``RetrievalPlan`` against the graph."""

    seed_entities: List[GraphEntityHit] = field(default_factory=list)
    entities: List[GraphEntityHit] = field(default_factory=list)
    modules: List[GraphModuleHit] = field(default_factory=list)
    edges: List[GraphEdgeHit] = field(default_factory=list)
    paths: List[GraphPathHit] = field(default_factory=list)
    external_symbols: List[Dict[str, Any]] = field(default_factory=list)
    ambiguous_candidates: List[GraphEntityHit] = field(default_factory=list)
    unresolved_targets: List[str] = field(default_factory=list)
    executed_queries: List[PlannedQuery] = field(default_factory=list)
    nodes_explored: int = 0
    edges_explored: int = 0
    execution_time_ms: float = 0.0
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "seed_entities": [e.to_dict() for e in self.seed_entities],
            "entities": [e.to_dict() for e in self.entities],
            "modules": [m.to_dict() for m in self.modules],
            "edges": [e.to_dict() for e in self.edges],
            "paths": [p.to_dict() for p in self.paths],
            "external_symbols": list(self.external_symbols),
            "ambiguous_candidates": [e.to_dict() for e in self.ambiguous_candidates],
            "unresolved_targets": list(self.unresolved_targets),
            "executed_queries": [q.to_dict() for q in self.executed_queries],
            "nodes_explored": self.nodes_explored,
            "edges_explored": self.edges_explored,
            "execution_time_ms": round(self.execution_time_ms, 3),
            "errors": list(self.errors),
        }


class GraphRetriever:
    """Executes approved ``RetrievalPlan`` queries against a live Neo4j driver or ``InMemoryGraphDB``."""

    def __init__(
        self,
        memory_db: Optional[InMemoryGraphDB] = None,
        driver: Any = None,
        database: str = "neo4j",
        timeout_seconds: float = 10.0,
    ) -> None:
        self.memory_db = memory_db
        self.driver = driver
        self.database = database
        self.timeout_seconds = timeout_seconds

    def execute_plan(self, plan: RetrievalPlan) -> GraphRetrievalResult:
        """Execute all steps in `plan`, resolving seeds and running bounded traversals."""
        t0 = time.perf_counter()
        res = GraphRetrievalResult()
        spec = plan.spec

        entity_map: Dict[str, GraphEntityHit] = {}
        module_map: Dict[str, GraphModuleHit] = {}
        edge_set: Set[Tuple[str, str, str, int]] = set()
        path_set: Set[Tuple[Tuple[str, ...], Tuple[str, ...]]] = set()
        ext_map: Dict[str, Dict[str, Any]] = {}

        def _register_entity(hit: GraphEntityHit) -> None:
            existing = entity_map.get(hit.id)
            if existing is None or hit.hop_distance < existing.hop_distance:
                entity_map[hit.id] = hit

        def _register_edge(edge: GraphEdgeHit) -> None:
            key = (edge.source_id, edge.rel_type, edge.target_id, edge.line)
            if key not in edge_set:
                edge_set.add(key)
                res.edges.append(edge)

        def _register_path(path: GraphPathHit) -> None:
            key = (path.node_ids, path.rel_types)
            if key not in path_set:
                path_set.add(key)
                res.paths.append(path)

        secondary_seeds: List[GraphEntityHit] = []

        try:
            for step in plan.steps:
                # 1. Seed lookup steps
                if step.purpose == "seed_lookup":
                    res.executed_queries.append(step)
                    candidates = self._run_seed_lookup(step, res)
                    if not candidates:
                        target_label = spec.qualified_name or spec.target_symbol or "<unknown>"
                        if target_label not in res.unresolved_targets:
                            res.unresolved_targets.append(target_label)
                    else:
                        chosen, ambiguous = self._disambiguate_seeds(candidates, spec)
                        for c in chosen:
                            c.role = "seed"
                            c.hop_distance = 0
                            c.retrieval_reason = f"Target symbol match for '{spec.qualified_name or spec.target_symbol}'"
                            res.seed_entities.append(c)
                            _register_entity(c)
                        if ambiguous:
                            res.ambiguous_candidates.extend(ambiguous)

                elif step.purpose == "secondary_seed_lookup":
                    res.executed_queries.append(step)
                    candidates = self._run_seed_lookup(step, res)
                    if not candidates:
                        if spec.secondary_symbol and spec.secondary_symbol not in res.unresolved_targets:
                            res.unresolved_targets.append(spec.secondary_symbol)
                    else:
                        for c in candidates[:2]:
                            c.role = "secondary_seed"
                            c.hop_distance = 0
                            c.retrieval_reason = f"Secondary endpoint symbol match for '{spec.secondary_symbol}'"
                            secondary_seeds.append(c)
                            _register_entity(c)

                # 2. Overview / module-level steps that don't depend on `$SEED_ID`
                elif "$SEED_ID" not in str(step.parameters.values()):
                    res.executed_queries.append(step)
                    self._run_general_step(step, res, _register_entity, module_map, _register_edge, _register_path, ext_map)

                # 3. Seed-dependent traversal steps
                else:
                    if not res.seed_entities:
                        continue
                    for seed in res.seed_entities:
                        if "$SECONDARY_SEED_ID" in str(step.parameters.values()):
                            for sec in secondary_seeds:
                                bound_params = dict(step.parameters)
                                bound_params["source_id"] = seed.id
                                bound_params["target_id"] = sec.id
                                bound_step = PlannedQuery(
                                    template_id=step.template_id,
                                    purpose=step.purpose,
                                    description=f"{step.description} ({seed.local_qualname} -> {sec.local_qualname})",
                                    cypher=step.cypher,
                                    parameters=bound_params,
                                    max_depth=step.max_depth,
                                    max_results=step.max_results,
                                )
                                res.executed_queries.append(bound_step)
                                self._run_general_step(
                                    bound_step, res, _register_entity, module_map, _register_edge, _register_path, ext_map, seed=seed
                                )
                        else:
                            bound_params = dict(step.parameters)
                            bound_params["target_id"] = seed.id
                            bound_step = PlannedQuery(
                                template_id=step.template_id,
                                purpose=step.purpose,
                                description=f"{step.description} (seed={seed.local_qualname})",
                                cypher=step.cypher,
                                parameters=bound_params,
                                max_depth=step.max_depth,
                                max_results=step.max_results,
                            )
                            res.executed_queries.append(bound_step)
                            self._run_general_step(
                                bound_step, res, _register_entity, module_map, _register_edge, _register_path, ext_map, seed=seed
                            )

        except Exception as exc:
            res.errors.append(f"Neo4j query execution error ({type(exc).__name__}): {exc}")

        res.entities = sorted(
            entity_map.values(),
            key=lambda e: (e.hop_distance, 0 if e.role == "seed" else 1, e.file_path, e.start_line),
        )
        res.modules = sorted(module_map.values(), key=lambda m: m.file_path)
        res.external_symbols = [ext_map[k] for k in sorted(ext_map.keys())]
        res.execution_time_ms = (time.perf_counter() - t0) * 1000.0
        return res

    # ── Disambiguation Logic ─────────────────────────────────────────────────

    def _disambiguate_seeds(
        self, candidates: List[GraphEntityHit], spec: QuerySpec
    ) -> Tuple[List[GraphEntityHit], List[GraphEntityHit]]:
        if len(candidates) <= 1:
            return candidates, []

        # 1. Exact qualified_name match
        if spec.qualified_name:
            exact_q = [
                c for c in candidates
                if c.qualified_name == spec.qualified_name or c.local_qualname == spec.qualified_name or c.id == spec.qualified_name
            ]
            if len(exact_q) == 1:
                return exact_q, []

        # 2. File constraint match
        if spec.file_constraint:
            fp_matches = [
                c for c in candidates
                if c.file_path == spec.file_constraint or c.file_path.endswith(spec.file_constraint)
            ]
            if len(fp_matches) == 1:
                return fp_matches, []
            if fp_matches:
                candidates = fp_matches

        # 3. Module constraint match
        if spec.module_constraint:
            mod_matches = [
                c for c in candidates
                if c.qualified_name.startswith(spec.module_constraint + ".")
            ]
            if len(mod_matches) == 1:
                return mod_matches, []

        # 4. Entity kind filter
        if spec.entity_kind_filter:
            kind_matches = [c for c in candidates if c.kind == spec.entity_kind_filter]
            if len(kind_matches) == 1:
                return kind_matches, []
            if kind_matches:
                candidates = kind_matches

        # Multiple candidates remain ambiguous: return all as ambiguous_candidates AND keep top candidates as seeds
        return candidates[:3], candidates

    # ── Execution Dispatch (Live Neo4j Driver vs InMemoryGraphDB) ────────────

    def _run_seed_lookup(self, step: PlannedQuery, res: GraphRetrievalResult) -> List[GraphEntityHit]:
        if self.memory_db is not None:
            return self._mem_seed_lookup(step, res)
        rows = self._driver_read(step.cypher, step.parameters)
        hits: List[GraphEntityHit] = []
        for r in rows:
            res.nodes_explored += 1
            ent_dict = r.get("entity") or {}
            linked = r.get("linked_chunk_ids") or []
            hits.append(self._dict_to_entity_hit(ent_dict, linked_chunks=linked))
        return hits

    def _run_general_step(
        self,
        step: PlannedQuery,
        res: GraphRetrievalResult,
        register_entity,
        module_map: Dict[str, GraphModuleHit],
        register_edge,
        register_path,
        ext_map: Dict[str, Dict[str, Any]],
        seed: Optional[GraphEntityHit] = None,
    ) -> None:
        if self.memory_db is not None:
            self._mem_general_step(
                step, res, register_entity, module_map, register_edge, register_path, ext_map, seed=seed
            )
            return

        rows = self._driver_read(step.cypher, step.parameters)
        tid = step.template_id

        for row in rows:
            res.nodes_explored += 1
            if tid in (TemplateId.FIND_CALLERS, TemplateId.FIND_CALLEES):
                nb = row.get("neighbor")
                ed = row.get("edge")
                if nb:
                    hit = self._dict_to_entity_hit(nb, role="direct_neighbor", hop_distance=1)
                    direction_label = "calls" if tid == TemplateId.FIND_CALLERS else "is called by"
                    hit.retrieval_reason = (
                        f"Direct 1-hop neighbor: `{hit.qualified_name}` {direction_label} `{seed.qualified_name if seed else ''}`"
                    )
                    register_entity(hit)
                if ed:
                    res.edges_explored += 1
                    register_edge(GraphEdgeHit(**ed, hop=1))

            elif tid == TemplateId.FIND_EXTERNAL_CALLEES:
                ext = row.get("external_symbol")
                ed = row.get("edge")
                if ext and ext.get("name"):
                    ext_map[ext["name"]] = ext
                if ed:
                    res.edges_explored += 1
                    register_edge(GraphEdgeHit(**ed, hop=1))

            elif tid in (
                TemplateId.DEPENDENCY_TRACE_OUTGOING,
                TemplateId.DEPENDENCY_TRACE_INCOMING,
                TemplateId.INHERITANCE_BASES,
                TemplateId.INHERITANCE_SUBCLASSES,
            ):
                hop = int(row.get("hop_distance") or 1)
                n_ids = tuple(row.get("node_ids") or ())
                n_names = tuple(row.get("node_names") or ())
                r_types = tuple(row.get("rel_types") or ())
                if n_ids and r_types:
                    res.edges_explored += len(r_types)
                    path_hit = GraphPathHit(node_ids=n_ids, node_names=n_names, rel_types=r_types, hop_distance=hop)
                    register_path(path_hit)
                nb = row.get("neighbor")
                if nb:
                    role = "direct_neighbor" if hop == 1 else "multi_hop"
                    hit = self._dict_to_entity_hit(nb, role=role, hop_distance=hop)
                    hit.retrieval_reason = f"Reached via {hop}-hop {tid.value} traversal"
                    register_entity(hit)

            elif tid == TemplateId.SHORTEST_DEPENDENCY_PATHS:
                hop = int(row.get("hop_distance") or 1)
                n_ids = tuple(row.get("node_ids") or ())
                n_names = tuple(row.get("node_names") or ())
                r_types = tuple(row.get("rel_types") or ())
                if n_ids and r_types:
                    res.edges_explored += len(r_types)
                    register_path(GraphPathHit(node_ids=n_ids, node_names=n_names, rel_types=r_types, hop_distance=hop))

            elif tid == TemplateId.MODULE_IMPORTS_OUTGOING:
                m_dict = row.get("module")
                if m_dict and m_dict.get("id"):
                    module_map[m_dict["id"]] = GraphModuleHit(
                        id=m_dict["id"],
                        file_path=m_dict.get("file_path", ""),
                        module_name=m_dict.get("module_name", ""),
                        language=m_dict.get("language", ""),
                        line_count=int(m_dict.get("line_count") or 0),
                        status=m_dict.get("status", "ok"),
                        docstring=m_dict.get("docstring"),
                    )
                for ed in row.get("internal_imports") or []:
                    if ed:
                        res.edges_explored += 1
                        register_edge(GraphEdgeHit(**ed, hop=1))
                for ed in row.get("external_imports") or []:
                    if ed:
                        res.edges_explored += 1
                        register_edge(GraphEdgeHit(**ed, hop=1))
                        ext_map[ed["target_name"]] = {"name": ed["target_name"], "kind": "external_module"}

            elif tid == TemplateId.MODULE_IMPORTS_INCOMING:
                ed = row.get("edge")
                if ed:
                    res.edges_explored += 1
                    register_edge(GraphEdgeHit(**ed, hop=1))

            elif tid == TemplateId.FILE_OVERVIEW:
                m_dict = row.get("module")
                c_ids = [c for c in (row.get("chunk_ids") or []) if c]
                if m_dict and m_dict.get("id"):
                    module_map[m_dict["id"]] = GraphModuleHit(
                        id=m_dict["id"],
                        file_path=m_dict.get("file_path", ""),
                        module_name=m_dict.get("module_name", ""),
                        language=m_dict.get("language", ""),
                        line_count=int(m_dict.get("line_count") or 0),
                        status=m_dict.get("status", "ok"),
                        docstring=m_dict.get("docstring"),
                        chunk_ids=c_ids,
                    )
                for ent_d in row.get("entities") or []:
                    if ent_d and ent_d.get("id"):
                        hit = self._dict_to_entity_hit(ent_d, role="module_member", hop_distance=1)
                        hit.retrieval_reason = f"Defined in file `{hit.file_path}`"
                        register_entity(hit)

            elif tid == TemplateId.ARCHITECTURE_OVERVIEW:
                m_dict = row.get("module")
                if m_dict and m_dict.get("id"):
                    module_map[m_dict["id"]] = GraphModuleHit(
                        id=m_dict["id"],
                        file_path=m_dict.get("file_path", ""),
                        module_name=m_dict.get("module_name", ""),
                        language=m_dict.get("language", ""),
                        line_count=int(m_dict.get("line_count") or 0),
                        status=m_dict.get("status", "ok"),
                        docstring=m_dict.get("docstring"),
                    )
                for ent_d in row.get("top_entities") or []:
                    if ent_d and ent_d.get("id"):
                        hit = self._dict_to_entity_hit(ent_d, role="architecture_hub", hop_distance=1)
                        hit.retrieval_reason = f"Top-level architectural entity in `{hit.file_path}`"
                        register_entity(hit)
                for ed in row.get("cross_file_edges") or []:
                    if ed:
                        res.edges_explored += 1
                        register_edge(GraphEdgeHit(**ed, hop=1))

    def _driver_read(self, cypher: str, parameters: Dict[str, Any]) -> List[Dict[str, Any]]:
        if self.driver is None:
            raise ConnectionError("No Neo4j driver or InMemoryGraphDB configured on GraphRetriever")
        if hasattr(self.driver, "execute_query"):
            records, _, _ = self.driver.execute_query(
                cypher, parameters_=parameters, database_=self.database
            )
            return [dict(r) for r in records]
        with self.driver.session(database=self.database, default_access_mode="READ") as session:
            result = session.run(cypher, parameters, timeout=self.timeout_seconds)
            return [dict(r) for r in result]

    # ── InMemoryGraphDB Execution (Mirrors Parameterized Cypher Templates) ───

    def _node_to_entity_hit(
        self, node: GraphNode, role: str = "seed", hop_distance: int = 0, reason: str = ""
    ) -> GraphEntityHit:
        assert self.memory_db is not None
        p = node.properties
        # Discover linked chunks via (:Entity)-[:HAS_CHUNK]->(:Chunk)
        linked_chunks = [
            r.target_id
            for r in self.memory_db._out_edges.get(node.id, [])
            if r.rel_type == "HAS_CHUNK"
        ]
        chunk_ids = list(p.get("chunk_ids") or linked_chunks)
        return GraphEntityHit(
            id=node.id,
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
            chunk_ids=chunk_ids,
            role=role,
            hop_distance=hop_distance,
            retrieval_reason=reason,
        )

    def _dict_to_entity_hit(
        self, d: Dict[str, Any], linked_chunks: Optional[List[str]] = None, role: str = "seed", hop_distance: int = 0
    ) -> GraphEntityHit:
        c_ids = list(d.get("chunk_ids") or linked_chunks or [])
        if not c_ids and d.get("primary_chunk_id"):
            c_ids = [d["primary_chunk_id"]]
        return GraphEntityHit(
            id=d.get("id", ""),
            name=d.get("name", ""),
            local_qualname=d.get("local_qualname", ""),
            qualified_name=d.get("qualified_name", ""),
            kind=d.get("kind", "function"),
            language=d.get("language", "python"),
            file_path=d.get("file_path", ""),
            start_line=int(d.get("start_line") or 1),
            end_line=int(d.get("end_line") or 1),
            def_line=int(d.get("def_line") or 1),
            header_end_line=int(d.get("header_end_line") or 1),
            signature=d.get("signature", ""),
            decorators=list(d.get("decorators") or []),
            is_async=bool(d.get("is_async", False)),
            docstring=d.get("docstring"),
            enclosing_class=d.get("enclosing_class"),
            enclosing_function=d.get("enclosing_function"),
            bases=list(d.get("bases") or []),
            calls=list(d.get("calls") or []),
            primary_chunk_id=d.get("primary_chunk_id"),
            chunk_ids=c_ids,
            role=role,
            hop_distance=hop_distance,
        )

    def _mem_seed_lookup(self, step: PlannedQuery, res: GraphRetrievalResult) -> List[GraphEntityHit]:
        assert self.memory_db is not None
        params = step.parameters
        sym = params.get("symbol")
        qname = params.get("qualified_name")
        fp_filter = params.get("file_constraint")
        kind_filter = params.get("kind_filter")
        limit = int(params.get("limit") or 25)

        matches: List[Tuple[int, GraphNode]] = []
        for node in self.memory_db.nodes.values():
            if "Entity" not in node.labels:
                continue
            res.nodes_explored += 1
            p = node.properties
            if fp_filter and p.get("file_path") != fp_filter and not str(p.get("file_path", "")).endswith(fp_filter):
                continue
            if kind_filter and p.get("kind") != kind_filter:
                continue

            if step.template_id == TemplateId.QUALIFIED_SYMBOL_LOOKUP:
                if (
                    p.get("qualified_name") == qname
                    or p.get("local_qualname") == qname
                    or node.id == qname
                    or (qname and str(p.get("qualified_name", "")).endswith("." + qname))
                ):
                    rank = 0 if p.get("qualified_name") == qname else 1
                    matches.append((rank, node))
            else:
                if qname and (
                    p.get("qualified_name") == qname
                    or p.get("local_qualname") == qname
                    or node.id == qname
                    or str(p.get("qualified_name", "")).endswith("." + qname)
                ):
                    matches.append((0, node))
                elif sym and (
                    p.get("name") == sym
                    or p.get("local_qualname") == sym
                    or p.get("qualified_name") == sym
                ):
                    rank = 1 if p.get("name") == sym else 2
                    matches.append((rank, node))

        matches.sort(key=lambda pair: (pair[0], pair[1].properties.get("file_path", ""), pair[1].properties.get("start_line", 0)))
        return [self._node_to_entity_hit(n) for _, n in matches[:limit]]

    def _mem_general_step(
        self,
        step: PlannedQuery,
        res: GraphRetrievalResult,
        register_entity,
        module_map: Dict[str, GraphModuleHit],
        register_edge,
        register_path,
        ext_map: Dict[str, Dict[str, Any]],
        seed: Optional[GraphEntityHit] = None,
    ) -> None:
        assert self.memory_db is not None
        db = self.memory_db
        tid = step.template_id
        params = step.parameters
        limit = int(params.get("limit") or 25)

        if tid == TemplateId.FIND_CALLERS:
            target_id = params["target_id"]
            target_node = db.nodes.get(target_id)
            if not target_node:
                return
            count = 0
            for rel in db._in_edges.get(target_id, []):
                res.edges_explored += 1
                if rel.rel_type != "CALLS":
                    continue
                caller_node = db.nodes.get(rel.source_id)
                if not caller_node or "Entity" not in caller_node.labels:
                    continue
                res.nodes_explored += 1
                reason = f"Direct caller of `{target_node.properties.get('qualified_name', target_id)}`"
                hit = self._node_to_entity_hit(caller_node, role="direct_neighbor", hop_distance=1, reason=reason)
                register_entity(hit)
                register_edge(
                    GraphEdgeHit(
                        source_id=caller_node.id,
                        source_name=caller_node.properties.get("qualified_name", caller_node.id),
                        rel_type="CALLS",
                        target_id=target_node.id,
                        target_name=target_node.properties.get("qualified_name", target_node.id),
                        line=int(rel.properties.get("line") or caller_node.properties.get("def_line") or 1),
                        file_path=rel.properties.get("file_path") or caller_node.properties.get("file_path", ""),
                        is_external=False,
                        hop=1,
                    )
                )
                count += 1
                if count >= limit:
                    break

        elif tid == TemplateId.FIND_CALLEES:
            target_id = params["target_id"]
            caller_node = db.nodes.get(target_id)
            if not caller_node:
                return
            count = 0
            for rel in db._out_edges.get(target_id, []):
                res.edges_explored += 1
                if rel.rel_type != "CALLS":
                    continue
                callee_node = db.nodes.get(rel.target_id)
                if not callee_node or "Entity" not in callee_node.labels:
                    continue
                res.nodes_explored += 1
                reason = f"Direct callee invoked by `{caller_node.properties.get('qualified_name', target_id)}`"
                hit = self._node_to_entity_hit(callee_node, role="direct_neighbor", hop_distance=1, reason=reason)
                register_entity(hit)
                register_edge(
                    GraphEdgeHit(
                        source_id=caller_node.id,
                        source_name=caller_node.properties.get("qualified_name", caller_node.id),
                        rel_type="CALLS",
                        target_id=callee_node.id,
                        target_name=callee_node.properties.get("qualified_name", callee_node.id),
                        line=int(rel.properties.get("line") or caller_node.properties.get("def_line") or 1),
                        file_path=rel.properties.get("file_path") or caller_node.properties.get("file_path", ""),
                        is_external=False,
                        hop=1,
                    )
                )
                count += 1
                if count >= limit:
                    break

        elif tid == TemplateId.FIND_EXTERNAL_CALLEES:
            target_id = params["target_id"]
            caller_node = db.nodes.get(target_id)
            if not caller_node:
                return
            count = 0
            for rel in db._out_edges.get(target_id, []):
                res.edges_explored += 1
                if rel.rel_type != "CALLS_EXTERNAL":
                    continue
                ext_node = db.nodes.get(rel.target_id)
                if not ext_node:
                    continue
                res.nodes_explored += 1
                ext_name = ext_node.properties.get("name", rel.target_id)
                ext_map[ext_name] = {
                    "name": ext_name,
                    "kind": ext_node.properties.get("kind", "external_callable"),
                }
                register_edge(
                    GraphEdgeHit(
                        source_id=caller_node.id,
                        source_name=caller_node.properties.get("qualified_name", caller_node.id),
                        rel_type="CALLS_EXTERNAL",
                        target_id=ext_node.id,
                        target_name=ext_name,
                        line=int(rel.properties.get("line") or caller_node.properties.get("def_line") or 1),
                        file_path=rel.properties.get("file_path") or caller_node.properties.get("file_path", ""),
                        is_external=True,
                        hop=1,
                    )
                )
                count += 1
                if count >= limit:
                    break

        elif tid in (
            TemplateId.DEPENDENCY_TRACE_OUTGOING,
            TemplateId.DEPENDENCY_TRACE_INCOMING,
            TemplateId.INHERITANCE_BASES,
            TemplateId.INHERITANCE_SUBCLASSES,
        ):
            start_id = params["target_id"]
            if start_id not in db.nodes:
                return
            allowed_rels = (
                {"INHERITS"}
                if tid in (TemplateId.INHERITANCE_BASES, TemplateId.INHERITANCE_SUBCLASSES)
                else {"CALLS", "INHERITS"}
            )
            outgoing = tid in (TemplateId.DEPENDENCY_TRACE_OUTGOING, TemplateId.INHERITANCE_BASES)
            max_d = step.max_depth

            # BFS traversal up to max_d preserving exact paths
            queue: collections.deque = collections.deque([(start_id, [start_id], [])])
            visited_at_depth: Dict[str, int] = {start_id: 0}
            emitted = 0

            while queue and emitted < limit:
                cur_id, path_nodes, path_rels = queue.popleft()
                cur_depth = len(path_rels)
                if cur_depth >= max_d:
                    continue

                adj = db._out_edges.get(cur_id, []) if outgoing else db._in_edges.get(cur_id, [])
                for rel in adj:
                    res.edges_explored += 1
                    if rel.rel_type not in allowed_rels:
                        continue
                    nxt_id = rel.target_id if outgoing else rel.source_id
                    if nxt_id in path_nodes:
                        continue
                    nxt_node = db.nodes.get(nxt_id)
                    if not nxt_node or "Entity" not in nxt_node.labels:
                        continue
                    res.nodes_explored += 1
                    hop = cur_depth + 1
                    new_nodes = path_nodes + [nxt_id]
                    new_rels = path_rels + [rel.rel_type]

                    # Order path nodes in true directed order (source -> ... -> target)
                    ordered_ids = tuple(new_nodes if outgoing else reversed(new_nodes))
                    ordered_names = tuple(
                        db.nodes[nid].properties.get("qualified_name") or db.nodes[nid].properties.get("name", nid)
                        for nid in ordered_ids
                    )
                    ordered_rels = tuple(new_rels if outgoing else reversed(new_rels))
                    path_hit = GraphPathHit(
                        node_ids=ordered_ids,
                        node_names=ordered_names,
                        rel_types=ordered_rels,
                        hop_distance=hop,
                    )
                    register_path(path_hit)

                    src_n = db.nodes[rel.source_id]
                    dst_n = db.nodes[rel.target_id]
                    register_edge(
                        GraphEdgeHit(
                            source_id=rel.source_id,
                            source_name=src_n.properties.get("qualified_name", rel.source_id),
                            rel_type=rel.rel_type,
                            target_id=rel.target_id,
                            target_name=dst_n.properties.get("qualified_name", rel.target_id),
                            line=int(rel.properties.get("line") or src_n.properties.get("def_line") or 1),
                            file_path=rel.properties.get("file_path") or src_n.properties.get("file_path", ""),
                            is_external=False,
                            hop=hop,
                        )
                    )

                    role = "direct_neighbor" if hop == 1 else "multi_hop"
                    reason = f"{hop}-hop {rel.rel_type} dependency ({path_hit.summary})"
                    hit = self._node_to_entity_hit(nxt_node, role=role, hop_distance=hop, reason=reason)
                    register_entity(hit)
                    emitted += 1
                    if emitted >= limit:
                        break
                    if nxt_id not in visited_at_depth or hop < visited_at_depth[nxt_id]:
                        visited_at_depth[nxt_id] = hop
                        queue.append((nxt_id, new_nodes, new_rels))

        elif tid == TemplateId.SHORTEST_DEPENDENCY_PATHS:
            src_id = params["source_id"]
            dst_id = params["target_id"]
            if src_id not in db.nodes or dst_id not in db.nodes:
                return
            max_d = step.max_depth
            queue = collections.deque([(src_id, [src_id], [])])
            seen: Set[str] = {src_id}
            while queue:
                cur_id, p_nodes, p_rels = queue.popleft()
                if len(p_rels) >= max_d:
                    continue
                for rel in db._out_edges.get(cur_id, []) + db._in_edges.get(cur_id, []):
                    res.edges_explored += 1
                    if rel.rel_type not in {"CALLS", "INHERITS", "CONTAINS"}:
                        continue
                    nxt_id = rel.target_id if rel.source_id == cur_id else rel.source_id
                    if nxt_id in seen:
                        continue
                    seen.add(nxt_id)
                    new_nodes = p_nodes + [nxt_id]
                    new_rels = p_rels + [rel.rel_type]
                    if nxt_id == dst_id:
                        names = tuple(
                            db.nodes[nid].properties.get("qualified_name") or db.nodes[nid].properties.get("name", nid)
                            for nid in new_nodes
                        )
                        register_path(
                            GraphPathHit(
                                node_ids=tuple(new_nodes),
                                node_names=names,
                                rel_types=tuple(new_rels),
                                hop_distance=len(new_rels),
                            )
                        )
                        for mid_id in new_nodes:
                            mid_node = db.nodes.get(mid_id)
                            if mid_node and "Entity" in mid_node.labels and mid_id not in (src_id, dst_id):
                                register_entity(
                                    self._node_to_entity_hit(
                                        mid_node,
                                        role="multi_hop",
                                        hop_distance=1,
                                        reason="Intermediate entity on shortest dependency path",
                                    )
                                )
                        return
                    queue.append((nxt_id, new_nodes, new_rels))

        elif tid == TemplateId.MODULE_IMPORTS_OUTGOING:
            fp = params.get("file_path") or ""
            mod_name = params.get("module_name") or ""
            mod_id = params.get("module_id") or ""
            for node in db.nodes.values():
                if "Module" not in node.labels:
                    continue
                p = node.properties
                if (
                    node.id == mod_id
                    or p.get("file_path") == fp
                    or (fp and str(p.get("file_path", "")).endswith(fp))
                    or (mod_name and p.get("module_name") == mod_name)
                ):
                    res.nodes_explored += 1
                    module_map[node.id] = self._mem_module_hit(node)
                    for rel in db._out_edges.get(node.id, []):
                        res.edges_explored += 1
                        if rel.rel_type == "IMPORTS" and rel.target_id in db.nodes:
                            t_node = db.nodes[rel.target_id]
                            t_name = (
                                t_node.properties.get("qualified_name")
                                or t_node.properties.get("module_name")
                                or t_node.id
                            )
                            register_edge(
                                GraphEdgeHit(
                                    source_id=node.id,
                                    source_name=p.get("module_name") or p.get("file_path", node.id),
                                    rel_type="IMPORTS",
                                    target_id=t_node.id,
                                    target_name=t_name,
                                    line=int(rel.properties.get("line") or 1),
                                    file_path=p.get("file_path", ""),
                                    is_external=False,
                                    hop=1,
                                )
                            )
                            if "Entity" in t_node.labels:
                                register_entity(
                                    self._node_to_entity_hit(
                                        t_node,
                                        role="direct_neighbor",
                                        hop_distance=1,
                                        reason=f"Imported by module `{p.get('file_path')}`",
                                    )
                                )
                        elif rel.rel_type == "IMPORTS_EXTERNAL" and rel.target_id in db.nodes:
                            ext_n = db.nodes[rel.target_id]
                            ext_name = ext_n.properties.get("name", rel.target_id)
                            ext_map[ext_name] = {"name": ext_name, "kind": "external_module"}
                            register_edge(
                                GraphEdgeHit(
                                    source_id=node.id,
                                    source_name=p.get("module_name") or p.get("file_path", node.id),
                                    rel_type="IMPORTS_EXTERNAL",
                                    target_id=ext_n.id,
                                    target_name=ext_name,
                                    line=int(rel.properties.get("line") or 1),
                                    file_path=p.get("file_path", ""),
                                    is_external=True,
                                    hop=1,
                                )
                            )

        elif tid == TemplateId.MODULE_IMPORTS_INCOMING:
            sym = params.get("symbol") or ""
            fp = params.get("file_path") or ""
            for rel in db.relationships:
                if rel.rel_type not in ("IMPORTS", "IMPORTS_EXTERNAL"):
                    continue
                res.edges_explored += 1
                t_node = db.nodes.get(rel.target_id)
                s_node = db.nodes.get(rel.source_id)
                if not t_node or not s_node:
                    continue
                tp = t_node.properties
                if (
                    t_node.id == params.get("target_id")
                    or tp.get("name") == sym
                    or tp.get("qualified_name") == sym
                    or tp.get("module_name") == sym
                    or (fp and tp.get("file_path") == fp)
                ):
                    register_edge(
                        GraphEdgeHit(
                            source_id=s_node.id,
                            source_name=s_node.properties.get("module_name") or s_node.properties.get("file_path", s_node.id),
                            rel_type=rel.rel_type,
                            target_id=t_node.id,
                            target_name=tp.get("qualified_name") or tp.get("module_name") or tp.get("name", t_node.id),
                            line=int(rel.properties.get("line") or 1),
                            file_path=s_node.properties.get("file_path", ""),
                            is_external=(rel.rel_type == "IMPORTS_EXTERNAL"),
                            hop=1,
                        )
                    )
                    if "Module" in s_node.labels:
                        module_map[s_node.id] = self._mem_module_hit(s_node)

        elif tid == TemplateId.FILE_OVERVIEW:
            fp = params.get("file_path") or ""
            mod_name = params.get("module_name") or ""
            for node in db.nodes.values():
                if "Module" not in node.labels:
                    continue
                p = node.properties
                if (
                    p.get("file_path") == fp
                    or (fp and str(p.get("file_path", "")).endswith(fp))
                    or (mod_name and p.get("module_name") == mod_name)
                ):
                    res.nodes_explored += 1
                    m_hit = self._mem_module_hit(node)
                    module_map[node.id] = m_hit
                    # Collect all entities belonging to this file
                    for ent_node in db.nodes.values():
                        if "Entity" in ent_node.labels and ent_node.properties.get("file_path") == m_hit.file_path:
                            res.nodes_explored += 1
                            hit = self._node_to_entity_hit(
                                ent_node,
                                role="module_member",
                                hop_distance=1,
                                reason=f"Defined in file `{m_hit.file_path}`",
                            )
                            register_entity(hit)

        elif tid == TemplateId.ARCHITECTURE_OVERVIEW:
            for node in db.nodes.values():
                if "Module" in node.labels:
                    res.nodes_explored += 1
                    module_map[node.id] = self._mem_module_hit(node)
                    for rel in db._out_edges.get(node.id, []):
                        if rel.rel_type == "DEFINES" and rel.target_id in db.nodes:
                            ent_n = db.nodes[rel.target_id]
                            register_entity(
                                self._node_to_entity_hit(
                                    ent_n,
                                    role="architecture_hub",
                                    hop_distance=1,
                                    reason=f"Top-level symbol in `{node.properties.get('file_path')}`",
                                )
                            )
            for rel in db.relationships:
                if rel.rel_type in ("CALLS", "INHERITS", "IMPORTS"):
                    s_node = db.nodes.get(rel.source_id)
                    t_node = db.nodes.get(rel.target_id)
                    if s_node and t_node and s_node.properties.get("file_path") != t_node.properties.get("file_path"):
                        res.edges_explored += 1
                        register_edge(
                            GraphEdgeHit(
                                source_id=s_node.id,
                                source_name=s_node.properties.get("qualified_name") or s_node.properties.get("module_name", s_node.id),
                                rel_type=rel.rel_type,
                                target_id=t_node.id,
                                target_name=t_node.properties.get("qualified_name") or t_node.properties.get("module_name", t_node.id),
                                line=int(rel.properties.get("line") or 1),
                                file_path=s_node.properties.get("file_path", ""),
                                is_external=False,
                                hop=1,
                            )
                        )

    def _mem_module_hit(self, node: GraphNode) -> GraphModuleHit:
        assert self.memory_db is not None
        p = node.properties
        c_ids = [
            r.target_id
            for r in sorted(
                (r for r in self.memory_db._out_edges.get(node.id, []) if r.rel_type == "HAS_CHUNK"),
                key=lambda r: r.properties.get("order", 0),
            )
        ]
        return GraphModuleHit(
            id=node.id,
            file_path=p.get("file_path", ""),
            module_name=p.get("module_name", ""),
            language=p.get("language", ""),
            line_count=int(p.get("line_count") or 0),
            status=p.get("status", "ok"),
            docstring=p.get("docstring"),
            chunk_ids=c_ids,
        )
