"""Predefined, parameterized, read-only Cypher query templates for Neo4j GraphRAG.

Security & Schema Guarantees:
1. All user-derived values (`$symbol`, `$qualified_name`, `$target_id`, `$file_path`,
   `$limit`, etc.) are bound strictly as Cypher query parameters—never interpolated.
2. Because Neo4j Cypher syntax does not allow parameters inside variable-length path
   bounds (`*1..$depth`), bounded multi-hop queries are pre-instantiated in a fixed,
   read-only lookup dictionary keyed by validated integer depth `1..5`.
3. Every query matches the exact labels (`:Repository`, `:Module`, `:Entity`, `:Chunk`,
   `:ExternalSymbol`) and relationship types (`:HAS_MODULE`, `:DEFINES`, `:CONTAINS`,
   `:HAS_CHUNK`, `:PRIMARY_CHUNK`, `:PARENT_CHUNK`, `:NEXT_CHUNK`, `:CALLS`,
   `:CALLS_EXTERNAL`, `:INHERITS`, `:INHERITS_EXTERNAL`, `:IMPORTS`, `:IMPORTS_EXTERNAL`)
   produced by ``neo4j_ingestor.py``.
"""
from __future__ import annotations

import enum
from typing import Dict


class TemplateId(str, enum.Enum):
    """Identifiers of approved, read-only parameterized Cypher templates."""

    EXACT_SYMBOL_LOOKUP = "exact_symbol_lookup"
    QUALIFIED_SYMBOL_LOOKUP = "qualified_symbol_lookup"
    RESOLVE_CANDIDATE_SYMBOLS = "resolve_candidate_symbols"
    FIND_CALLERS = "find_callers"
    FIND_CALLEES = "find_callees"
    FIND_EXTERNAL_CALLEES = "find_external_callees"
    DEPENDENCY_TRACE_OUTGOING = "dependency_trace_outgoing"
    DEPENDENCY_TRACE_INCOMING = "dependency_trace_incoming"
    SHORTEST_DEPENDENCY_PATHS = "shortest_dependency_paths"
    INHERITANCE_BASES = "inheritance_bases"
    INHERITANCE_SUBCLASSES = "inheritance_subclasses"
    MODULE_IMPORTS_OUTGOING = "module_imports_outgoing"
    MODULE_IMPORTS_INCOMING = "module_imports_incoming"
    FILE_OVERVIEW = "file_overview"
    ARCHITECTURE_OVERVIEW = "architecture_overview"
    FETCH_CHUNKS_BY_IDS = "fetch_chunks_by_ids"
    FETCH_ENTITY_CHUNKS = "fetch_entity_chunks"


# Standard projection of an :Entity node so results are uniform across templates
_ENTITY_PROJECTION = """{
    id: e.id,
    name: e.name,
    local_qualname: e.local_qualname,
    qualified_name: e.qualified_name,
    kind: e.kind,
    language: e.language,
    file_path: e.file_path,
    start_line: e.start_line,
    end_line: e.end_line,
    def_line: e.def_line,
    header_end_line: e.header_end_line,
    signature: e.signature,
    decorators: coalesce(e.decorators, []),
    is_async: coalesce(e.is_async, false),
    docstring: e.docstring,
    enclosing_class: e.enclosing_class,
    enclosing_function: e.enclosing_function,
    bases: coalesce(e.bases, []),
    calls: coalesce(e.calls, []),
    primary_chunk_id: e.primary_chunk_id,
    chunk_ids: coalesce(e.chunk_ids, [])
}"""


CYPHER_TEMPLATES: Dict[TemplateId, str] = {
    TemplateId.EXACT_SYMBOL_LOOKUP: f"""
MATCH (e:Entity)
WHERE e.name = $symbol
  AND ($file_constraint IS NULL OR e.file_path = $file_constraint OR e.file_path ENDS WITH $file_constraint)
  AND ($kind_filter IS NULL OR e.kind = $kind_filter)
OPTIONAL MATCH (e)-[:HAS_CHUNK]->(c:Chunk)
WITH e, collect(c.id) AS linked_chunk_ids
RETURN {_ENTITY_PROJECTION} AS entity, linked_chunk_ids
ORDER BY e.file_path, e.start_line
LIMIT $limit
""".strip(),

    TemplateId.QUALIFIED_SYMBOL_LOOKUP: f"""
MATCH (e:Entity)
WHERE (e.qualified_name = $qualified_name
       OR e.local_qualname = $qualified_name
       OR e.id = $qualified_name
       OR e.qualified_name ENDS WITH ('.' + $qualified_name))
  AND ($file_constraint IS NULL OR e.file_path = $file_constraint OR e.file_path ENDS WITH $file_constraint)
  AND ($kind_filter IS NULL OR e.kind = $kind_filter)
OPTIONAL MATCH (e)-[:HAS_CHUNK]->(c:Chunk)
WITH e, collect(c.id) AS linked_chunk_ids
RETURN {_ENTITY_PROJECTION} AS entity, linked_chunk_ids
ORDER BY e.file_path, e.start_line
LIMIT $limit
""".strip(),

    TemplateId.RESOLVE_CANDIDATE_SYMBOLS: f"""
MATCH (e:Entity)
WHERE (e.name = $symbol
       OR e.local_qualname = $symbol
       OR e.qualified_name = $symbol
       OR ($qualified_name IS NOT NULL AND (
           e.qualified_name = $qualified_name
           OR e.local_qualname = $qualified_name
           OR e.id = $qualified_name
           OR e.qualified_name ENDS WITH ('.' + $qualified_name)
       )))
  AND ($file_constraint IS NULL OR e.file_path = $file_constraint OR e.file_path ENDS WITH $file_constraint)
  AND ($kind_filter IS NULL OR e.kind = $kind_filter)
OPTIONAL MATCH (e)-[:HAS_CHUNK]->(c:Chunk)
WITH e, collect(c.id) AS linked_chunk_ids
RETURN {_ENTITY_PROJECTION} AS entity, linked_chunk_ids
ORDER BY
  CASE
    WHEN $qualified_name IS NOT NULL AND e.qualified_name = $qualified_name THEN 0
    WHEN $qualified_name IS NOT NULL AND e.local_qualname = $qualified_name THEN 1
    WHEN e.name = $symbol THEN 2
    ELSE 3
  END,
  e.file_path,
  e.start_line
LIMIT $limit
""".strip(),

    TemplateId.FIND_CALLERS: """
MATCH (caller:Entity)-[rel:CALLS]->(target:Entity {id: $target_id})
OPTIONAL MATCH (caller)-[:HAS_CHUNK]->(c:Chunk)
WITH caller, rel, target, collect(c.id) AS caller_chunk_ids
RETURN {
    id: caller.id,
    name: caller.name,
    local_qualname: caller.local_qualname,
    qualified_name: caller.qualified_name,
    kind: caller.kind,
    language: caller.language,
    file_path: caller.file_path,
    start_line: caller.start_line,
    end_line: caller.end_line,
    def_line: caller.def_line,
    header_end_line: caller.header_end_line,
    signature: caller.signature,
    decorators: coalesce(caller.decorators, []),
    is_async: coalesce(caller.is_async, false),
    docstring: caller.docstring,
    enclosing_class: caller.enclosing_class,
    enclosing_function: caller.enclosing_function,
    bases: coalesce(caller.bases, []),
    calls: coalesce(caller.calls, []),
    primary_chunk_id: caller.primary_chunk_id,
    chunk_ids: coalesce(caller.chunk_ids, caller_chunk_ids)
} AS neighbor,
{
    source_id: caller.id,
    source_name: caller.qualified_name,
    rel_type: 'CALLS',
    target_id: target.id,
    target_name: target.qualified_name,
    line: coalesce(rel.line, caller.def_line),
    file_path: coalesce(rel.file_path, caller.file_path),
    is_external: false
} AS edge
ORDER BY caller.file_path, caller.start_line
LIMIT $limit
""".strip(),

    TemplateId.FIND_CALLEES: """
MATCH (caller:Entity {id: $target_id})-[rel:CALLS]->(callee:Entity)
OPTIONAL MATCH (callee)-[:HAS_CHUNK]->(c:Chunk)
WITH caller, rel, callee, collect(c.id) AS callee_chunk_ids
RETURN {
    id: callee.id,
    name: callee.name,
    local_qualname: callee.local_qualname,
    qualified_name: callee.qualified_name,
    kind: callee.kind,
    language: callee.language,
    file_path: callee.file_path,
    start_line: callee.start_line,
    end_line: callee.end_line,
    def_line: callee.def_line,
    header_end_line: callee.header_end_line,
    signature: callee.signature,
    decorators: coalesce(callee.decorators, []),
    is_async: coalesce(callee.is_async, false),
    docstring: callee.docstring,
    enclosing_class: callee.enclosing_class,
    enclosing_function: callee.enclosing_function,
    bases: coalesce(callee.bases, []),
    calls: coalesce(callee.calls, []),
    primary_chunk_id: callee.primary_chunk_id,
    chunk_ids: coalesce(callee.chunk_ids, callee_chunk_ids)
} AS neighbor,
{
    source_id: caller.id,
    source_name: caller.qualified_name,
    rel_type: 'CALLS',
    target_id: callee.id,
    target_name: callee.qualified_name,
    line: coalesce(rel.line, caller.def_line),
    file_path: coalesce(rel.file_path, caller.file_path),
    is_external: false
} AS edge
ORDER BY callee.file_path, callee.start_line
LIMIT $limit
""".strip(),

    TemplateId.FIND_EXTERNAL_CALLEES: """
MATCH (caller:Entity {id: $target_id})-[rel:CALLS_EXTERNAL]->(ext:ExternalSymbol)
RETURN {
    name: ext.name,
    kind: coalesce(ext.kind, 'external_callable')
} AS external_symbol,
{
    source_id: caller.id,
    source_name: caller.qualified_name,
    rel_type: 'CALLS_EXTERNAL',
    target_id: 'ext::' + ext.name,
    target_name: ext.name,
    line: coalesce(rel.line, caller.def_line),
    file_path: coalesce(rel.file_path, caller.file_path),
    is_external: true
} AS edge
ORDER BY ext.name
LIMIT $limit
""".strip(),

    TemplateId.MODULE_IMPORTS_OUTGOING: """
MATCH (m:Module)
WHERE m.id = $module_id OR m.file_path = $file_path OR m.file_path ENDS WITH $file_path OR m.module_name = $module_name
OPTIONAL MATCH (m)-[r_int:IMPORTS]->(target)
OPTIONAL MATCH (m)-[r_ext:IMPORTS_EXTERNAL]->(ext:ExternalSymbol)
RETURN m {
    .id, .file_path, .module_name, .language, .line_count, .status, .docstring
} AS module,
collect(DISTINCT CASE WHEN target IS NOT NULL THEN {
    source_id: m.id,
    source_name: m.module_name,
    rel_type: 'IMPORTS',
    target_id: target.id,
    target_name: coalesce(target.qualified_name, target.module_name, target.id),
    line: coalesce(r_int.line, 1),
    file_path: m.file_path,
    is_external: false
} END) AS internal_imports,
collect(DISTINCT CASE WHEN ext IS NOT NULL THEN {
    source_id: m.id,
    source_name: m.module_name,
    rel_type: 'IMPORTS_EXTERNAL',
    target_id: 'ext::' + ext.name,
    target_name: ext.name,
    line: coalesce(r_ext.line, 1),
    file_path: m.file_path,
    is_external: true
} END) AS external_imports
LIMIT $limit
""".strip(),

    TemplateId.MODULE_IMPORTS_INCOMING: """
MATCH (src)-[rel:IMPORTS]->(target)
WHERE target.id = $target_id
   OR target.file_path = $file_path
   OR target.module_name = $symbol
   OR target.name = $symbol
   OR target.qualified_name = $symbol
RETURN {
    source_id: src.id,
    source_name: coalesce(src.module_name, src.qualified_name, src.file_path, src.id),
    rel_type: 'IMPORTS',
    target_id: target.id,
    target_name: coalesce(target.qualified_name, target.module_name, target.id),
    line: coalesce(rel.line, 1),
    file_path: coalesce(src.file_path, ''),
    is_external: false
} AS edge
ORDER BY edge.file_path, edge.line
LIMIT $limit
""".strip(),

    TemplateId.FILE_OVERVIEW: f"""
MATCH (m:Module)
WHERE m.file_path = $file_path
   OR m.file_path ENDS WITH $file_path
   OR ($module_name IS NOT NULL AND m.module_name = $module_name)
OPTIONAL MATCH (m)-[:DEFINES]->(top:Entity)
OPTIONAL MATCH (top)-[:CONTAINS*0..2]->(e:Entity)
OPTIONAL MATCH (m)-[:HAS_CHUNK]->(ch:Chunk)
RETURN m {{
    .id, .file_path, .module_name, .language, .line_count, .status, .docstring
}} AS module,
collect(DISTINCT {_ENTITY_PROJECTION}) AS entities,
collect(DISTINCT ch.id) AS chunk_ids
LIMIT $limit
""".strip(),

    TemplateId.ARCHITECTURE_OVERVIEW: f"""
MATCH (m:Module)
OPTIONAL MATCH (m)-[:DEFINES]->(e:Entity)
OPTIONAL MATCH (e)-[r:CALLS|INHERITS]->(target:Entity)
WHERE target.file_path <> m.file_path
RETURN m {{
    .id, .file_path, .module_name, .language, .line_count, .status, .docstring
}} AS module,
collect(DISTINCT {_ENTITY_PROJECTION}) AS top_entities,
collect(DISTINCT CASE WHEN target IS NOT NULL THEN {{
    source_id: e.id,
    source_name: e.qualified_name,
    rel_type: type(r),
    target_id: target.id,
    target_name: target.qualified_name,
    line: coalesce(r.line, e.def_line),
    file_path: e.file_path,
    is_external: false
}} END) AS cross_file_edges
ORDER BY m.file_path
LIMIT $limit
""".strip(),

    TemplateId.FETCH_CHUNKS_BY_IDS: """
MATCH (c:Chunk)
WHERE c.id IN $chunk_ids
OPTIONAL MATCH (c)-[:PARENT_CHUNK]->(parent:Chunk)
RETURN c {
    .id, .file_path, .language, .chunk_type, .strategy,
    .start_line, .end_line, .size, .size_unit, .exceeds_limit,
    .parses_standalone, .content_hash, .qualified_name,
    .entity_id, .signature, .enclosing_class, .enclosing_function,
    .context_header, .text
} AS chunk,
parent.id AS parent_id
ORDER BY c.file_path, c.start_line
""".strip(),

    TemplateId.FETCH_ENTITY_CHUNKS: """
MATCH (e:Entity)
WHERE e.id IN $entity_ids
MATCH (e)-[:HAS_CHUNK]->(c:Chunk)
OPTIONAL MATCH (c)-[:PARENT_CHUNK]->(parent:Chunk)
RETURN e.id AS entity_id,
c {
    .id, .file_path, .language, .chunk_type, .strategy,
    .start_line, .end_line, .size, .size_unit, .exceeds_limit,
    .parses_standalone, .content_hash, .qualified_name,
    .entity_id, .signature, .enclosing_class, .enclosing_function,
    .context_header, .text
} AS chunk,
parent.id AS parent_id
ORDER BY c.file_path, c.start_line
""".strip(),
}


def build_bounded_traversal_cypher(template_id: TemplateId, max_depth: int) -> str:
    """Return a pre-validated, parameterized multi-hop Cypher query for `max_depth` in `1..5`.

    Cypher requires integer literals for variable-length path bounds (`*1..3`), so
    `max_depth` is clamped to `1..5` and selected from fixed templates.
    """
    depth = max(1, min(int(max_depth), 5))

    if template_id == TemplateId.DEPENDENCY_TRACE_OUTGOING:
        return f"""
MATCH path = (start:Entity {{id: $target_id}})-[:CALLS|INHERITS*1..{depth}]->(end:Entity)
WHERE start <> end
RETURN [n IN nodes(path) | n.id] AS node_ids,
       [n IN nodes(path) | coalesce(n.qualified_name, n.name)] AS node_names,
       [r IN relationships(path) | type(r)] AS rel_types,
       length(path) AS hop_distance,
       end {{
           .id, .name, .local_qualname, .qualified_name, .kind, .language,
           .file_path, .start_line, .end_line, .def_line, .header_end_line,
           .signature, .docstring, .enclosing_class, .enclosing_function,
           .primary_chunk_id,
           decorators: coalesce(end.decorators, []),
           is_async: coalesce(end.is_async, false),
           bases: coalesce(end.bases, []),
           calls: coalesce(end.calls, []),
           chunk_ids: coalesce(end.chunk_ids, [])
       }} AS neighbor
ORDER BY hop_distance ASC, end.file_path ASC, end.start_line ASC
LIMIT $limit
""".strip()

    if template_id == TemplateId.DEPENDENCY_TRACE_INCOMING:
        return f"""
MATCH path = (start:Entity)-[:CALLS|INHERITS*1..{depth}]->(end:Entity {{id: $target_id}})
WHERE start <> end
RETURN [n IN nodes(path) | n.id] AS node_ids,
       [n IN nodes(path) | coalesce(n.qualified_name, n.name)] AS node_names,
       [r IN relationships(path) | type(r)] AS rel_types,
       length(path) AS hop_distance,
       start {{
           .id, .name, .local_qualname, .qualified_name, .kind, .language,
           .file_path, .start_line, .end_line, .def_line, .header_end_line,
           .signature, .docstring, .enclosing_class, .enclosing_function,
           .primary_chunk_id,
           decorators: coalesce(start.decorators, []),
           is_async: coalesce(start.is_async, false),
           bases: coalesce(start.bases, []),
           calls: coalesce(start.calls, []),
           chunk_ids: coalesce(start.chunk_ids, [])
       }} AS neighbor
ORDER BY hop_distance ASC, start.file_path ASC, start.start_line ASC
LIMIT $limit
""".strip()

    if template_id == TemplateId.SHORTEST_DEPENDENCY_PATHS:
        return f"""
MATCH (start:Entity {{id: $source_id}}), (end:Entity {{id: $target_id}}),
      path = shortestPath((start)-[:CALLS|INHERITS|CONTAINS*1..{depth}]-(end))
WHERE start <> end
RETURN [n IN nodes(path) | n.id] AS node_ids,
       [n IN nodes(path) | coalesce(n.qualified_name, n.name)] AS node_names,
       [r IN relationships(path) | type(r)] AS rel_types,
       length(path) AS hop_distance
LIMIT $limit
""".strip()

    if template_id == TemplateId.INHERITANCE_BASES:
        return f"""
MATCH path = (sub:Entity {{id: $target_id}})-[:INHERITS*1..{depth}]->(base:Entity)
RETURN [n IN nodes(path) | n.id] AS node_ids,
       [n IN nodes(path) | coalesce(n.qualified_name, n.name)] AS node_names,
       [r IN relationships(path) | type(r)] AS rel_types,
       length(path) AS hop_distance,
       base {{
           .id, .name, .local_qualname, .qualified_name, .kind, .language,
           .file_path, .start_line, .end_line, .def_line, .header_end_line,
           .signature, .docstring, .enclosing_class, .enclosing_function,
           .primary_chunk_id,
           decorators: coalesce(base.decorators, []),
           is_async: coalesce(base.is_async, false),
           bases: coalesce(base.bases, []),
           calls: coalesce(base.calls, []),
           chunk_ids: coalesce(base.chunk_ids, [])
       }} AS neighbor
ORDER BY hop_distance ASC, base.file_path ASC
LIMIT $limit
""".strip()

    if template_id == TemplateId.INHERITANCE_SUBCLASSES:
        return f"""
MATCH path = (sub:Entity)-[:INHERITS*1..{depth}]->(base:Entity {{id: $target_id}})
RETURN [n IN nodes(path) | n.id] AS node_ids,
       [n IN nodes(path) | coalesce(n.qualified_name, n.name)] AS node_names,
       [r IN relationships(path) | type(r)] AS rel_types,
       length(path) AS hop_distance,
       sub {{
           .id, .name, .local_qualname, .qualified_name, .kind, .language,
           .file_path, .start_line, .end_line, .def_line, .header_end_line,
           .signature, .docstring, .enclosing_class, .enclosing_function,
           .primary_chunk_id,
           decorators: coalesce(sub.decorators, []),
           is_async: coalesce(sub.is_async, false),
           bases: coalesce(sub.bases, []),
           calls: coalesce(sub.calls, []),
           chunk_ids: coalesce(sub.chunk_ids, [])
       }} AS neighbor
ORDER BY hop_distance ASC, sub.file_path ASC
LIMIT $limit
""".strip()

    return CYPHER_TEMPLATES[template_id]
