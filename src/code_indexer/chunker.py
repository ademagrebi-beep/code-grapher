"""Hierarchical, syntax-aware chunking across 20+ programming languages.

Core invariant (the "partition model"): every non-blank line of a file belongs to
exactly one chunk. Hierarchy is expressed with ``parent_id`` / ``child_ids`` and the
entity records, never by repeating text. Chunks are contiguous line ranges sliced
from the original source, so ``Chunk.text`` is always exact.
"""
from __future__ import annotations

import ast
import hashlib
import textwrap
import warnings
from bisect import bisect_left, bisect_right
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

from .config import ChunkerConfig
from .models import (
    Chunk,
    ChunkMetadata,
    ChunkStrategy,
    ChunkType,
    ContainedDef,
    Entity,
    EntityKind,
    FileIndex,
    GraphEdge,
    ImportInfo,
    ParsedModule,
    StmtSpan,
)
from .parser import module_name_from_path, parse_source

_KIND_TO_TYPE = {
    EntityKind.CLASS: ChunkType.CLASS,
    EntityKind.STRUCT: ChunkType.CLASS,
    EntityKind.INTERFACE: ChunkType.CLASS,
    EntityKind.TRAIT: ChunkType.CLASS,
    EntityKind.IMPL: ChunkType.CLASS,
    EntityKind.ENUM: ChunkType.CLASS,
    EntityKind.TYPE_ALIAS: ChunkType.CLASS,
    EntityKind.NAMESPACE: ChunkType.CLASS,
    EntityKind.FUNCTION: ChunkType.FUNCTION,
    EntityKind.METHOD: ChunkType.METHOD,
    EntityKind.CONSTRUCTOR: ChunkType.METHOD,
}

_CONTAINER_KINDS: Set[EntityKind] = {
    EntityKind.CLASS,
    EntityKind.STRUCT,
    EntityKind.INTERFACE,
    EntityKind.TRAIT,
    EntityKind.IMPL,
    EntityKind.ENUM,
    EntityKind.NAMESPACE,
}

# (start_line, end_line, strategy, exceeds_limit)
_Piece = Tuple[int, int, ChunkStrategy, bool]


def chunk_source(
    source: str,
    file_path: str,
    config: Optional[ChunkerConfig] = None,
    module_name: Optional[str] = None,
    language: Optional[str] = None,
) -> FileIndex:
    """Parse and chunk one file's text in any supported language. ``file_path`` must be POSIX style."""
    if module_name is None:
        module_name = module_name_from_path(file_path)
    parsed = parse_source(source, file_path, module_name, language=language)
    chunks = chunk_module(parsed, config)
    edges = build_file_edges(parsed)
    return FileIndex(module=parsed.info, entities=parsed.entities, chunks=chunks, edges=edges)


def chunk_module(parsed: ParsedModule, config: Optional[ChunkerConfig] = None) -> List[Chunk]:
    """Chunk a parsed module. Also fills ``chunk_ids`` on ``parsed.info`` and its entities."""
    return _FileChunker(parsed, config or ChunkerConfig()).run()


def build_file_edges(parsed: ParsedModule) -> List[GraphEdge]:
    """Build intra-file and unresolved outbound Graph RAG edges (`imports`, `contains`, `inherits`, `calls`)."""
    edges: List[GraphEdge] = []
    file_path = parsed.info.file_path
    mod_id = parsed.info.id

    # 1. Module import edges
    for imp in parsed.info.imports:
        target = f"{imp.module}.{imp.name}" if (imp.module and imp.name and imp.name != "*") else (imp.module or imp.name or "")
        if target:
            edges.append(
                GraphEdge(
                    source_id=imp.scope or mod_id,
                    target_name=target,
                    kind="imports",
                    file_path=file_path,
                    line=imp.line,
                )
            )

    # 2. Entity containment, inheritance, and call edges
    local_by_name: Dict[str, str] = {}
    for e in parsed.entities:
        local_by_name[e.name] = e.id
        local_by_name[e.local_qualname] = e.id
        local_by_name[e.qualified_name] = e.id

    for e in parsed.entities:
        edges.append(
            GraphEdge(
                source_id=e.parent_entity_id,
                target_name=e.qualified_name,
                kind="contains",
                file_path=file_path,
                line=e.def_line,
                target_id=e.id,
            )
        )
        for base in e.bases:
            edges.append(
                GraphEdge(
                    source_id=e.id,
                    target_name=base,
                    kind="inherits",
                    file_path=file_path,
                    line=e.def_line,
                    target_id=local_by_name.get(base),
                )
            )
        for call_target in e.calls:
            normalized = call_target
            if normalized.startswith(("self.", "this.")) and e.enclosing_class:
                cls_short = e.enclosing_class.split(".")[-1]
                normalized = f"{cls_short}.{normalized.split('.', 1)[1]}"
            resolved = local_by_name.get(normalized) or local_by_name.get(call_target)
            edges.append(
                GraphEdge(
                    source_id=e.id,
                    target_name=call_target,
                    kind="calls",
                    file_path=file_path,
                    line=e.def_line,
                    target_id=resolved,
                )
            )
    return edges


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _parses_standalone(text: str, language: str = "python") -> bool:
    if language != "python":
        # Check balanced braces/parens for non-Python snippets
        dedented = textwrap.dedent(text).strip()
        if not dedented:
            return False
        return dedented.count("{") == dedented.count("}") and dedented.count("(") == dedented.count(")")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ast.parse(textwrap.dedent(text))
        return True
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False


class _FileChunker:
    def __init__(self, parsed: ParsedModule, config: ChunkerConfig) -> None:
        self.p = parsed
        self.cfg = config
        self.lines = parsed.lines
        self.language = parsed.info.language
        self.chunks: List[Chunk] = []
        self.by_id: Dict[str, Chunk] = {}
        self.entities: Dict[str, Entity] = {e.id: e for e in parsed.entities}
        self.ent_starts = [e.start_line for e in parsed.entities]
        self.start_lines = [line for line, _ in parsed.stmt_starts]
        self.protected_set: Set[int] = set(parsed.protected_headers)
        self.module_imports = [i for i in parsed.info.imports if i.scope is None and i.bound_name]
        self._counters: Counter = Counter()

    def run(self) -> List[Chunk]:
        n = len(self.lines)
        if self.p.info.status != "ok":
            self._emit_unparsed(n)
        else:
            self._emit_region(None, 1, n, self.p.module_body, None)
        self._link_entities()
        self.p.info.chunk_ids = [c.id for c in self.chunks]
        return self.chunks

    def _text(self, a: int, b: int) -> str:
        return "".join(self.lines[a - 1 : b])

    def _blank(self, i: int) -> bool:
        return not self.lines[i - 1].strip()

    def _size(self, a: int, b: int) -> int:
        return self.cfg.size_measure.measure(self._text(a, b))

    def _trim(self, a: int, b: int) -> Optional[Tuple[int, int]]:
        while a <= b and self._blank(a):
            a += 1
        while b >= a and self._blank(b):
            b -= 1
        return (a, b) if a <= b else None

    def _is_comment_line(self, ln: int) -> bool:
        s = self.lines[ln - 1].strip()
        if not s:
            return False
        if self.language in {"python", "ruby", "shell", "elixir"}:
            return s.startswith("#")
        if self.language in {"sql", "lua"}:
            return s.startswith("--") or s.startswith("/*") or s.startswith("*")
        return s.startswith(("//", "/*", "*", "#")) and not s.startswith(("#[", "#![", "#include", "#define", "#if", "#endif"))

    def _extend_up(self, start: int, floor: int) -> int:
        """Pull ``start`` up over directly-adjacent comment lines (same indentation) and clause headers."""
        indent = self._indent(start)
        ln = start - 1
        if self.cfg.include_leading_comments:
            while ln > floor:
                if self._is_comment_line(ln) and (self.language != "python" or self._indent(ln) == indent):
                    ln -= 1
                else:
                    break
        # Never leave a clause header (`else:`, `finally:`, `catch`, `except`) dangling at the end of the previous chunk
        while ln > floor and ln in self.protected_set:
            ln -= 1
        return ln + 1

    def _indent(self, i: int) -> int:
        s = self.lines[i - 1]
        return len(s) - len(s.lstrip())

    def _emit_region(
        self, owner: Optional[Entity], lo: int, hi: int, spans: List[StmtSpan], parent_id: Optional[str]
    ) -> None:
        prev_end = lo - 1
        run_start = lo
        for sp in spans:
            if sp.entity_id is not None:
                ent = self.entities[sp.entity_id]
                unit_start = max(self._extend_up(sp.start_line, prev_end), run_start)
                self._emit_run(owner, run_start, unit_start - 1, parent_id)
                self._emit_entity(ent, unit_start, sp.end_line, parent_id)
                run_start = sp.end_line + 1
            prev_end = max(prev_end, sp.end_line)
        self._emit_run(owner, run_start, hi, parent_id)

    def _emit_run(self, owner: Optional[Entity], a: int, b: int, parent_id: Optional[str]) -> None:
        rng = self._trim(a, b)
        if rng is None:
            return
        if owner is None:
            ctype, role, strat = ChunkType.MODULE_CODE, "code", ChunkStrategy.MODULE_STATEMENTS
        else:
            ctype, role, strat = ChunkType.BODY, "body", ChunkStrategy.ENTITY_BODY
        for s, e, st, exceeds in self._pieces(rng[0], rng[1], strat, unparsed=False):
            self._make_chunk(s, e, ctype, st, owner, role, parent_id, exceeds)

    def _emit_entity(self, ent: Entity, a: int, b: int, parent_id: Optional[str]) -> None:
        has_member_defs = any(sp.entity_id is not None for sp in ent.body)
        force_split = self.cfg.split_classes_into_methods and ent.kind in _CONTAINER_KINDS and has_member_defs

        if not force_split and self._size(a, b) <= self.cfg.max_chunk_size:
            self._make_chunk(
                a, b, _KIND_TO_TYPE[ent.kind], ChunkStrategy.COMPLETE_ENTITY, ent, "whole", parent_id, False
            )
            return

        # Oversized or class-split: emit HEADER chunk(s), then body region under the head chunk
        hdr_hi = min(ent.header_end_line, b)
        rng = self._trim(a, hdr_hi)
        assert rng is not None
        head: Optional[Chunk] = None
        for s, e, st, exceeds in self._pieces(rng[0], rng[1], ChunkStrategy.ENTITY_HEADER, unparsed=False):
            ch = self._make_chunk(
                s, e, ChunkType.HEADER, st, ent, "header", parent_id if head is None else head.id, exceeds
            )
            head = head or ch
        assert head is not None
        if hdr_hi < b:
            self._emit_region(ent, hdr_hi + 1, b, ent.body, head.id)

    def _emit_unparsed(self, n: int) -> None:
        rng = self._trim(1, n) if n else None
        if rng is None:
            return
        for s, e, _st, exceeds in self._pieces(rng[0], rng[1], ChunkStrategy.UNPARSED_FALLBACK, unparsed=True):
            self._make_chunk(s, e, ChunkType.UNPARSED, ChunkStrategy.UNPARSED_FALLBACK, None, "unparsed", None, exceeds)

    def _pieces(self, a: int, b: int, whole: ChunkStrategy, unparsed: bool) -> List[_Piece]:
        if self._size(a, b) <= self.cfg.max_chunk_size:
            return [(a, b, whole, False)]
        return self._split_range(a, b, unparsed)

    def _candidates(self, a: int, b: int, unparsed: bool) -> List[Tuple[int, int]]:
        if unparsed:
            return [
                (i, 0)
                for i in range(a + 1, b + 1)
                if self._blank(i - 1) and not self._blank(i) and not self.lines[i - 1][0].isspace()
            ]
        lo = bisect_right(self.start_lines, a)
        hi = bisect_right(self.start_lines, b)
        return self.p.stmt_starts[lo:hi]

    def _split_range(self, a: int, b: int, unparsed: bool) -> List[_Piece]:
        limit = self.cfg.max_chunk_size
        cands = self._candidates(a, b, unparsed)
        cand_lines = [line for line, _ in cands]
        stmt_strategy = ChunkStrategy.UNPARSED_FALLBACK if unparsed else ChunkStrategy.STATEMENT_SPLIT
        line_strategy = ChunkStrategy.UNPARSED_FALLBACK if unparsed else ChunkStrategy.LINE_SPLIT
        pieces: List[_Piece] = []
        strategy = stmt_strategy
        pos = a
        while pos <= b:
            if self._blank(pos):
                pos += 1
                continue
            if self._size(pos, b) <= limit:
                pieces.append((pos, b, strategy, False))
                break
            chosen = self._pick_cut(pos, iter(cands[bisect_right(cand_lines, pos) :]), attach_comments=True)
            if chosen is not None:
                strategy = stmt_strategy
            else:
                q = self._max_fitting_line(pos, b)
                blank_starts = (
                    (i, 0)
                    for i in range(pos + 1, min(b, q + 2) + 1)
                    if self._blank(i - 1) and not self._blank(i)
                )
                chosen = self._pick_cut(pos, blank_starts, attach_comments=False)
                strategy = line_strategy
                if chosen is None:
                    end = q
                    while end > pos and (self._blank(end) or end in self.protected_set):
                        end -= 1
                    chosen = (end + 1, end)
            new_start, end = chosen
            pieces.append((pos, end, strategy, self._size(pos, end) > limit))
            pos = new_start
        return pieces

    def _pick_cut(self, pos: int, cands, attach_comments: bool) -> Optional[Tuple[int, int]]:
        limit = self.cfg.max_chunk_size
        fill = limit * self.cfg.min_piece_fill
        fits: List[Tuple[int, int, int, int]] = []
        for line, depth in cands:
            if line <= pos:
                continue
            new_start = self._extend_up(line, pos) if attach_comments else line
            if new_start <= pos:
                continue
            end = new_start - 1
            while end > pos and self._blank(end):
                end -= 1
            if end in self.protected_set:
                continue
            size = self._size(pos, end)
            if size > limit:
                break
            fits.append((new_start, end, depth, size))
        if not fits:
            return None
        good = [f for f in fits if f[3] >= fill]
        best = min(good, key=lambda f: (f[2], -f[0])) if good else max(fits, key=lambda f: f[0])
        return best[0], best[1]

    def _max_fitting_line(self, pos: int, b: int) -> int:
        lo, hi = pos, b
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._size(pos, mid) <= self.cfg.max_chunk_size:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _make_chunk(
        self,
        a: int,
        b: int,
        ctype: ChunkType,
        strategy: ChunkStrategy,
        owner: Optional[Entity],
        role: str,
        parent_id: Optional[str],
        exceeds: bool,
    ) -> Chunk:
        text = self._text(a, b)
        base = owner.id if owner else self.p.info.id
        if role == "whole":
            cid = f"{base}@whole"
        else:
            self._counters[(base, role)] += 1
            cid = f"{base}@{role}.{self._counters[(base, role)]}"
        measure = self.cfg.size_measure
        size = measure.measure(text)
        meta = ChunkMetadata(
            strategy=strategy,
            module_name=self.p.info.module_name,
            entity_kind=owner.kind if owner else None,
            signature=owner.signature if owner else None,
            enclosing_class=owner.enclosing_class if owner else None,
            enclosing_function=owner.enclosing_function if owner else None,
            size=size,
            size_unit=measure.unit,
            max_size=self.cfg.max_chunk_size,
            exceeds_limit=exceeds or size > self.cfg.max_chunk_size,
            parses_standalone=_parses_standalone(text, self.language),
            content_hash=_hash(text),
            language=self.language,
            bases=list(owner.bases) if owner else [],
            calls=list(owner.calls) if owner else [],
            candidate_imports=self._candidate_imports(a, b),
            contained_definitions=self._contained(a, b, owner),
        )
        chunk = Chunk(
            id=cid,
            file_path=self.p.info.file_path,
            chunk_type=ctype,
            start_line=a,
            end_line=b,
            text=text,
            qualified_name=owner.qualified_name if owner else (self.p.info.module_name or None),
            entity_id=base,
            metadata=meta,
            parent_id=parent_id,
        )
        self.chunks.append(chunk)
        self.by_id[cid] = chunk
        if parent_id is not None:
            self.by_id[parent_id].child_ids.append(cid)
        return chunk

    def _candidate_imports(self, a: int, b: int) -> List[ImportInfo]:
        out = []
        for imp in self.module_imports:
            if a <= imp.line and imp.end_line <= b:
                continue
            uses = self.p.name_lines.get(imp.bound_name or "")
            if uses:
                i = bisect_left(uses, a)
                if i < len(uses) and uses[i] <= b:
                    out.append(imp)
        return out

    def _contained(self, a: int, b: int, owner: Optional[Entity]) -> List[ContainedDef]:
        out = []
        ents = self.p.entities
        i = bisect_left(self.ent_starts, a)
        while i < len(ents) and ents[i].start_line <= b:
            e = ents[i]
            if e.end_line <= b and (owner is None or e.id != owner.id):
                out.append(ContainedDef(e.id, e.qualified_name, e.kind, e.start_line, e.end_line))
            i += 1
        return out

    def _link_entities(self) -> None:
        ends = [c.end_line for c in self.chunks]
        for e in self.p.entities:
            i = bisect_left(ends, e.start_line)
            ids: List[str] = []
            primary: Optional[str] = None
            while i < len(self.chunks) and self.chunks[i].start_line <= e.end_line:
                c = self.chunks[i]
                ids.append(c.id)
                if primary is None and c.start_line <= e.def_line <= c.end_line:
                    primary = c.id
                i += 1
            e.chunk_ids = ids
            e.primary_chunk_id = primary
