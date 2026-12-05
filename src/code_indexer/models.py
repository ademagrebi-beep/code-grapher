"""Plain, human-readable data models shared by the parser, chunker, and repository layers.

Source text lives only in ``Chunk.text``. Descriptive metadata, hierarchy links,
and Graph RAG relationships live in ``ChunkMetadata``, ``Entity``, ``ModuleInfo``,
and ``GraphEdge`` so raw source code and graph metadata never get mixed up.
"""
from __future__ import annotations

import enum
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


class ChunkType(str, enum.Enum):
    MODULE_CODE = "module_code"  # top-level statements outside any definition
    CLASS = "class"              # a complete class / struct / interface / trait / impl / enum
    FUNCTION = "function"        # a complete standalone function
    METHOD = "method"            # a complete method / constructor inside a type
    HEADER = "header"            # decorators/attributes + signature + docstring of a split def
    BODY = "body"                # statement block inside a split definition
    UNPARSED = "unparsed"        # fallback for files with syntax errors


class EntityKind(str, enum.Enum):
    CLASS = "class"
    STRUCT = "struct"
    INTERFACE = "interface"
    TRAIT = "trait"
    IMPL = "impl"
    ENUM = "enum"
    TYPE_ALIAS = "type_alias"
    NAMESPACE = "namespace"
    FUNCTION = "function"
    METHOD = "method"
    CONSTRUCTOR = "constructor"


class ChunkStrategy(str, enum.Enum):
    COMPLETE_ENTITY = "complete_entity"      # whole definition kept in one chunk
    MODULE_STATEMENTS = "module_statements"  # whole module-level statements
    ENTITY_HEADER = "entity_header"          # header of an oversized or split definition
    ENTITY_BODY = "entity_body"              # whole statements of an oversized definition
    STATEMENT_SPLIT = "statement_split"      # over-limit run split at statement boundaries
    LINE_SPLIT = "line_split"                # over-limit statement split at line boundaries
    UNPARSED_FALLBACK = "unparsed_fallback"  # file did not parse; line-based pieces


@dataclass(frozen=True)
class ImportInfo:
    """One imported module or symbol."""

    module: Optional[str]      # module/package path (e.g. "a.b", "react", "fmt")
    name: Optional[str]        # imported symbol name ("*" for wildcard, None for whole-module import)
    asname: Optional[str]      # local alias if renamed
    level: int                 # leading dots for relative imports (0 for absolute)
    is_from: bool              # True for `from X import Y` / destructured imports
    line: int
    end_line: int
    scope: Optional[str]       # entity id of enclosing definition, or None at module level
    conditional: bool          # inside if/try/switch rather than directly at top of scope
    bound_name: Optional[str]  # local identifier bound in code (None for wildcard imports)


@dataclass(frozen=True)
class StmtSpan:
    start_line: int            # includes decorators/attributes for definitions
    end_line: int
    entity_id: Optional[str]   # set when the statement is a direct definition in this scope


@dataclass(frozen=True)
class ContainedDef:
    entity_id: str
    qualified_name: str
    kind: EntityKind
    start_line: int
    end_line: int


@dataclass(frozen=True)
class GraphEdge:
    """A directed relationship for Graph RAG (`source_id` --[kind]--> `target_id` or `target_name`)."""

    source_id: str                 # entity id or module id where the relation originates
    target_name: str               # raw symbol or module name referenced (e.g. "Account.deposit", "os.getcwd")
    kind: str                      # "calls" | "inherits" | "implements" | "imports" | "contains"
    file_path: str
    line: int
    target_id: Optional[str] = None  # resolved entity/module id within the repository (if found)

    def to_dict(self) -> Dict[str, Any]:
        return _plain(asdict(self))


@dataclass
class Entity:
    """A logical code entity (class, struct, interface, trait, impl, enum, function, method).

    Acts as the primary node candidate in a Code Intelligence / Graph RAG knowledge graph.
    """

    id: str
    kind: EntityKind
    name: str
    local_qualname: str          # "Foo.bar"
    qualified_name: str          # "pkg.mod.Foo.bar"
    file_path: str
    start_line: int              # first decorator/attribute line (or keyword line)
    end_line: int
    def_line: int                # line of the `def`/`class`/`fn`/`func` keyword
    header_end_line: int         # last line of signature + docstring
    signature: str               # normalized or cleaned signature string
    decorators: List[str]
    is_async: bool
    docstring: Optional[str]     # cleaned docstring or leading doc comment
    docstring_range: Optional[Tuple[int, int]]
    parent_entity_id: str        # enclosing entity id, or the module id
    enclosing_class: Optional[str]     # qualified name of nearest enclosing type/class
    enclosing_function: Optional[str]  # qualified name of nearest enclosing function/method
    direct: bool                 # True when directly in scope body (False inside if/try/...)
    language: str = "python"
    bases: List[str] = field(default_factory=list)   # base classes / implemented interfaces / traits
    calls: List[str] = field(default_factory=list)   # ordered unique function/method calls inside this entity
    body: List[StmtSpan] = field(default_factory=list, repr=False)
    chunk_ids: List[str] = field(default_factory=list)
    primary_chunk_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = _plain(asdict(self))
        d.pop("body", None)
        return d

    def pretty(self) -> str:
        """Human-readable one-line summary of the entity and its graph connections."""
        loc = f"L{self.start_line}-L{self.end_line}"
        parts = [f"[{self.kind.value.upper()}] {self.qualified_name} ({loc})"]
        if self.bases:
            parts.append(f"inherits={', '.join(self.bases)}")
        if self.calls:
            shown = ", ".join(self.calls[:6]) + ("..." if len(self.calls) > 6 else "")
            parts.append(f"calls=[{shown}]")
        return " | ".join(parts)


@dataclass
class ModuleInfo:
    """Module/file-level metadata. ``id`` is also the module-level graph node id."""

    id: str
    file_path: str
    module_name: str
    line_count: int
    content_hash: str
    language: str = "python"
    status: str = "ok"                   # "ok" | "syntax_error"
    error: Optional[str] = None
    docstring: Optional[str] = None
    docstring_range: Optional[Tuple[int, int]] = None
    imports: List[ImportInfo] = field(default_factory=list)
    entity_ids: List[str] = field(default_factory=list)
    chunk_ids: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return _plain(asdict(self))


@dataclass
class ParsedModule:
    """Language-agnostic parser output consumed by the chunker."""

    info: ModuleInfo
    entities: List[Entity]
    lines: List[str]
    module_body: List[StmtSpan]
    stmt_starts: List[Tuple[int, int]]       # (line, depth) of statement boundaries
    name_lines: Dict[str, List[int]]         # identifier -> sorted 1-based lines where it appears
    protected_headers: List[int] = field(default_factory=list)  # clause lines (`else:`, `catch`, `finally`) that must not be orphaned


@dataclass
class ChunkMetadata:
    strategy: ChunkStrategy
    module_name: str
    entity_kind: Optional[EntityKind]
    signature: Optional[str]
    enclosing_class: Optional[str]
    enclosing_function: Optional[str]
    size: int
    size_unit: str
    max_size: int
    exceeds_limit: bool
    parses_standalone: bool
    content_hash: str
    language: str = "python"
    bases: List[str] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    candidate_imports: List[ImportInfo] = field(default_factory=list)
    contained_definitions: List[ContainedDef] = field(default_factory=list)


@dataclass
class Chunk:
    id: str
    file_path: str                           # repo-relative, POSIX separators
    chunk_type: ChunkType
    start_line: int                          # 1-based, inclusive
    end_line: int                            # inclusive
    text: str                                # exact source lines, original line endings
    qualified_name: Optional[str]
    entity_id: str                           # owning entity id (module id for module-level text)
    metadata: ChunkMetadata
    parent_id: Optional[str] = None          # parent chunk (header chunk of a split definition)
    child_ids: List[str] = field(default_factory=list)

    def to_dict(self, include_text: bool = True) -> Dict[str, Any]:
        d = _plain(asdict(self))
        if not include_text:
            d.pop("text")
        return d

    @property
    def context_header(self) -> str:
        """Human- and LLM-readable context banner summarizing scope, signature, imports, and calls."""
        comment_prefix = "--" if self.metadata.language == "sql" else ("//" if self.metadata.language not in {"python", "ruby", "shell", "elixir"} else "#")
        lines = [
            f"{comment_prefix} File      : {self.file_path} (lines {self.start_line}-{self.end_line}) [{self.metadata.language}]",
            f"{comment_prefix} Chunk ID  : {self.id} ({self.chunk_type.value}, {self.metadata.strategy.value}, {self.metadata.size} {self.metadata.size_unit})",
        ]
        if self.qualified_name:
            lines.append(f"{comment_prefix} Symbol    : {self.qualified_name}")
        if self.metadata.enclosing_class or self.metadata.enclosing_function:
            scopes = [s for s in (self.metadata.enclosing_class, self.metadata.enclosing_function) if s]
            lines.append(f"{comment_prefix} Enclosing : {' > '.join(scopes)}")
        if self.metadata.signature:
            lines.append(f"{comment_prefix} Signature : {self.metadata.signature}")
        if self.metadata.bases:
            lines.append(f"{comment_prefix} Inherits  : {', '.join(self.metadata.bases)}")
        if self.metadata.candidate_imports:
            imps = [i.bound_name or i.module or "" for i in self.metadata.candidate_imports if i.bound_name or i.module]
            if imps:
                lines.append(f"{comment_prefix} Imports   : {', '.join(imps)}")
        if self.metadata.calls:
            lines.append(f"{comment_prefix} Calls     : {', '.join(self.metadata.calls[:10])}")
        if self.metadata.contained_definitions:
            defs = [f"{d.qualified_name} ({d.kind.value})" for d in self.metadata.contained_definitions]
            lines.append(f"{comment_prefix} Contains  : {', '.join(defs)}")
        return "\n".join(lines)

    def render_for_llm(self) -> str:
        """Return the chunk with its human-readable context header prepended to the exact source text."""
        body = self.text if self.text.endswith("\n") else self.text + "\n"
        return f"{self.context_header}\n\n{body}"

    def pretty(self, show_code: bool = True) -> str:
        """Format the chunk as a clean, human-readable box for terminal or notebook inspection."""
        bar = "─" * 78
        header = (
            f"┌{bar}\n"
            f"│ CHUNK: {self.id}\n"
            f"│ Type : {self.chunk_type.value:<12} | Strategy: {self.metadata.strategy.value:<17} "
            f"| Lines: {self.start_line}..{self.end_line} ({self.metadata.size} {self.metadata.size_unit})\n"
            f"│ Lang : {self.metadata.language:<12} | Symbol  : {self.qualified_name or '<module>'}\n"
        )
        extras = []
        if self.metadata.signature:
            extras.append(f"│ Sig  : {self.metadata.signature}")
        if self.parent_id:
            extras.append(f"│ Parent: {self.parent_id}")
        if self.child_ids:
            extras.append(f"│ Children ({len(self.child_ids)}): {', '.join(self.child_ids[:4])}{'...' if len(self.child_ids) > 4 else ''}")
        if self.metadata.bases:
            extras.append(f"│ Inherits: {', '.join(self.metadata.bases)}")
        if self.metadata.calls:
            extras.append(f"│ Calls   : {', '.join(self.metadata.calls[:8])}")
        if self.metadata.candidate_imports:
            names = [i.bound_name for i in self.metadata.candidate_imports if i.bound_name]
            extras.append(f"│ Imports : {', '.join(names)}")
        if self.metadata.contained_definitions:
            names = [d.qualified_name for d in self.metadata.contained_definitions]
            extras.append(f"│ Nested  : {', '.join(names)}")
        meta_block = ("\n".join(extras) + "\n") if extras else ""
        if not show_code:
            return f"{header}{meta_block}└{bar}"
        numbered_lines = []
        for idx, raw_line in enumerate(self.text.splitlines(), start=self.start_line):
            numbered_lines.append(f"│ {idx:4d} │ {raw_line}")
        code_block = "\n".join(numbered_lines)
        return f"{header}{meta_block}├{bar}\n{code_block}\n└{bar}"


@dataclass
class FileIndex:
    module: ModuleInfo
    entities: List[Entity]
    chunks: List[Chunk]
    edges: List[GraphEdge] = field(default_factory=list)

    def pretty(self, show_code: bool = False) -> str:
        """Human-readable summary of a single indexed file."""
        lines = [
            f"═══ File: {self.module.file_path} [{self.module.language}] ({self.module.line_count} lines, status={self.module.status}) ═══",
            f"  Module   : {self.module.module_name or '<root>'} (id: {self.module.id})",
            f"  Imports  : {len(self.module.imports)} | Entities: {len(self.entities)} | Chunks: {len(self.chunks)} | Graph Edges: {len(self.edges)}",
        ]
        if self.entities:
            lines.append("  Entities :")
            for ent in self.entities:
                lines.append(f"    • {ent.pretty()}")
        if self.chunks:
            lines.append("  Chunks   :")
            for ch in self.chunks:
                if show_code:
                    lines.append(ch.pretty(show_code=True))
                else:
                    parent_note = f" (parent={ch.parent_id.split('::')[-1]})" if ch.parent_id else ""
                    lines.append(
                        f"    • {ch.id:<48} [{ch.chunk_type.value:<11}] "
                        f"L{ch.start_line:03d}-L{ch.end_line:03d} ({ch.metadata.size} {ch.metadata.size_unit}){parent_note}"
                    )
        return "\n".join(lines)


@dataclass(frozen=True)
class FileIssue:
    file_path: str
    kind: str      # read_error | decode_error | too_large | syntax_error | internal_error | walk_error
    message: str


@dataclass
class RepositoryIndex:
    files: List[FileIndex] = field(default_factory=list)
    issues: List[FileIssue] = field(default_factory=list)
    edges: List[GraphEdge] = field(default_factory=list)

    @property
    def modules(self) -> List[ModuleInfo]:
        return [f.module for f in self.files]

    @property
    def entities(self) -> List[Entity]:
        return [e for f in self.files for e in f.entities]

    @property
    def chunks(self) -> List[Chunk]:
        return [c for f in self.files for c in f.chunks]

    def chunk_map(self) -> Dict[str, Chunk]:
        return {c.id: c for c in self.chunks}

    def entity_map(self) -> Dict[str, Entity]:
        return {e.id: e for e in self.entities}

    def to_dict(self, include_text: bool = True) -> Dict[str, Any]:
        return {
            "modules": [m.to_dict() for m in self.modules],
            "entities": [e.to_dict() for e in self.entities],
            "chunks": [c.to_dict(include_text) for c in self.chunks],
            "edges": [e.to_dict() for e in self.edges],
            "issues": [_plain(asdict(i)) for i in self.issues],
        }

    def format_tree(self) -> str:
        """Render the repository's files, entities, and chunk hierarchy as an ASCII tree."""
        out: List[str] = []
        out.append(
            f"Repository Index ({len(self.files)} files, {len(self.entities)} entities, "
            f"{len(self.chunks)} chunks, {len(self.edges)} graph edges)"
        )
        for fi_idx, fi in enumerate(self.files):
            is_last_file = fi_idx == len(self.files) - 1
            branch = "└── " if is_last_file else "├── "
            prefix = "    " if is_last_file else "│   "
            out.append(f"{branch}{fi.module.file_path} [{fi.module.language}] ({len(fi.chunks)} chunks, {len(fi.entities)} entities)")
            top_chunks = [c for c in fi.chunks if c.parent_id is None]
            by_id = {c.id: c for c in fi.chunks}

            def _render_chunk(ch: Chunk, indent: str, is_last: bool) -> None:
                marker = "└── " if is_last else "├── "
                role_label = f"{ch.chunk_type.value}:{ch.metadata.strategy.value}"
                sig = f" — {ch.metadata.signature}" if ch.metadata.signature else ""
                out.append(
                    f"{indent}{marker}{ch.id.split('::')[-1]} [{role_label}] "
                    f"L{ch.start_line}-L{ch.end_line} ({ch.metadata.size} {ch.metadata.size_unit}){sig}"
                )
                child_indent = indent + ("    " if is_last else "│   ")
                for c_i, cid in enumerate(ch.child_ids):
                    child = by_id.get(cid)
                    if child:
                        _render_chunk(child, child_indent, c_i == len(ch.child_ids) - 1)

            for c_idx, ch in enumerate(top_chunks):
                _render_chunk(ch, prefix, c_idx == len(top_chunks) - 1)
        return "\n".join(out)

    def to_markdown(self, include_chunks: bool = True, include_edges: bool = True) -> str:
        """Generate a clean, human-readable Markdown report of the indexed repository."""
        langs: Dict[str, int] = {}
        for m in self.modules:
            langs[m.language] = langs.get(m.language, 0) + 1
        lang_summary = ", ".join(f"{k} ({v})" for k, v in sorted(langs.items())) or "none"

        lines = [
            "# Repository Code Intelligence & Graph RAG Index",
            "",
            f"- **Files Indexed**: {len(self.files)} ({lang_summary})",
            f"- **Logical Entities (Graph Nodes)**: {len(self.entities)}",
            f"- **Source Chunks (Retrieval Units)**: {len(self.chunks)}",
            f"- **Resolved/Extracted Graph Edges**: {len(self.edges)}",
            f"- **Issues**: {len(self.issues)}",
            "",
            "## Entities (Graph Nodes)",
            "",
            "| Entity ID | Kind | Language | Lines | Signature | Inherits | Calls |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
        for e in self.entities:
            sig = (e.signature or "").replace("|", "\\|")
            bases = ", ".join(e.bases) if e.bases else "—"
            calls = ", ".join(e.calls[:5]) + ("..." if len(e.calls) > 5 else "") if e.calls else "—"
            lines.append(
                f"| `{e.id}` | `{e.kind.value}` | {e.language} | L{e.start_line}–L{e.end_line} | `{sig}` | {bases} | {calls} |"
            )

        if include_chunks:
            lines.extend([
                "",
                "## Chunks (Vector / Hybrid Retrieval Units)",
                "",
                "| Chunk ID | Type | Strategy | Lines | Size | Parent Chunk |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ])
            for c in self.chunks:
                parent = f"`{c.parent_id}`" if c.parent_id else "—"
                lines.append(
                    f"| `{c.id}` | `{c.chunk_type.value}` | `{c.metadata.strategy.value}` "
                    f"| L{c.start_line}–L{c.end_line} | {c.metadata.size} {c.metadata.size_unit} | {parent} |"
                )

        if include_edges and self.edges:
            lines.extend([
                "",
                "## Graph RAG Edges (Relationships)",
                "",
                "| Source Node | Edge Kind | Target Symbol | Resolved Target Node | Location |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ])
            for edge in self.edges[:100]:
                resolved = f"`{edge.target_id}`" if edge.target_id else "*(external/unresolved)*"
                lines.append(
                    f"| `{edge.source_id}` | **{edge.kind.upper()}** | `{edge.target_name}` | {resolved} | `{edge.file_path}:L{edge.line}` |"
                )
        return "\n".join(lines)


def _plain(obj: Any) -> Any:
    if isinstance(obj, enum.Enum):
        return obj.value
    if isinstance(obj, dict):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    return obj
