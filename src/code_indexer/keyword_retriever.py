"""Modular keyword-based lexical retrieval engine (`KeywordRetriever`) for Code Intelligence GraphRAG.

Complements the Neo4j structural graph retriever by finding relevant source-code chunks
when a natural-language question does not contain a known function, class, or file name,
as well as supporting exact symbol lookups, partial identifier matching, and comment/docstring
search across 20+ programming languages.

Key capabilities:
1. Code-aware lexical analysis:
   - Preserves case-sensitive full identifiers (`verifyToken`, `AuthService`, `MAX_RETRIES`).
   - Splits `camelCase`, `PascalCase`, acronym runs (`parseHTTPResponse` -> `parse`, `http`, `response`),
     `snake_case`, `kebab-case`, and path/module segments into normalized sub-tokens.
   - Applies lightweight deterministic suffix stemming (`authentication`/`authenticating` -> `authenticat`)
     so natural-language concepts match code identifiers and comments.
2. Stopword & programming-keyword filtering:
   - Prevents ubiquitous language keywords (`def`, `return`, `self`, `this`, `function`, `const`,
     `public`, `void`, `int`, `string`, `async`, `import`, etc.) and English filler words from
     dominating rankings.
3. Multi-field BM25F scoring + structural lexical boosts:
   - Scores across 6 weighted chunk fields (`symbol`, `signature`, `docstring`, `path`,
     `identifiers`, `code`) with per-field length normalization (`k1`, `b_f`).
   - Applies explicit boosts for exact symbol matches, partial identifier prefix/substring matches,
     multi-term query coverage, and phrase adjacency in docstrings/comments.
4. Full metadata & provenance preservation:
   - Every `KeywordSearchHit` retains the canonical `chunk_id`, `file_path`, `language`,
     `qualified_name`, `entity_id`, `chunk_type`, `strategy`, `start_line`, `end_line`,
     `signature`, `text`, `context_header`, field score breakdown, and `.to_code_snippet()`
     conversion to `RetrievedCodeSnippet`.
   - Remains 100% independent of Neo4j graph traversal logic and uses zero vector embeddings.
"""
from __future__ import annotations

import collections
import logging
import math
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Counter, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from .code_retriever import RetrievedCodeSnippet
from .models import Chunk, Entity, ModuleInfo, RepositoryIndex
from .neo4j_ingestor import InMemoryGraphDB
from .parser import scan_source_lines, split_lines

logger = logging.getLogger(__name__)


# ── Stopwords & Multi-Language Programming Keywords ──────────────────────────

NATURAL_LANGUAGE_STOPWORDS: FrozenSet[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
        "any", "are", "aren", "as", "at", "be", "because", "been", "before", "being",
        "below", "between", "both", "but", "by", "can", "cannot", "could", "couldn",
        "did", "didn", "do", "does", "doesn", "doing", "don", "down", "during", "each",
        "few", "find", "for", "from", "further", "get", "give", "had", "hadn", "has",
        "hasn", "have", "haven", "having", "he", "her", "here", "hers", "herself",
        "him", "himself", "his", "how", "i", "if", "in", "into", "is", "isn", "it",
        "its", "itself", "just", "let", "list", "look", "make", "me", "might", "more",
        "most", "must", "my", "myself", "need", "no", "nor", "not", "now", "of", "off",
        "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out",
        "over", "own", "please", "same", "see", "shan", "she", "should", "shouldn",
        "show", "so", "some", "such", "tell", "than", "that", "the", "their", "theirs",
        "them", "themselves", "then", "there", "these", "they", "this", "those",
        "through", "to", "too", "under", "until", "up", "us", "use", "used", "using",
        "very", "want", "was", "wasn", "way", "we", "were", "weren", "what", "when",
        "where", "which", "while", "who", "whom", "why", "will", "with", "would",
        "wouldn", "you", "your", "yours", "yourself", "yourselves", "code", "codebase",
        "file", "files", "function", "functions", "method", "methods", "class",
        "classes", "module", "modules", "project", "repo", "repository", "implemented",
        "implementation", "implements", "work", "works", "working", "handle", "handled",
        "handles", "handling",
    }
)

PROGRAMMING_KEYWORD_STOPWORDS: FrozenSet[str] = frozenset(
    {
        # Python / general
        "def", "class", "return", "self", "cls", "none", "true", "false", "pass",
        "break", "continue", "yield", "async", "await", "import", "from", "as",
        "try", "except", "finally", "raise", "with", "assert", "lambda", "nonlocal",
        "global", "del", "elif", "else", "for", "while", "in", "is", "not", "and", "or",
        # TypeScript / JavaScript
        "function", "const", "let", "var", "export", "default", "interface", "type",
        "implements", "extends", "new", "this", "super", "typeof", "instanceof",
        "void", "undefined", "null", "readonly", "declare", "namespace", "any",
        "number", "string", "boolean", "promise", "record", "partial",
        # Go / Rust / C / C++ / Java / C# / Kotlin / Swift
        "func", "fn", "pub", "crate", "mod", "use", "impl", "trait", "struct", "enum",
        "mut", "ref", "match", "move", "unsafe", "extern", "where", "package",
        "defer", "chan", "go", "select", "fallthrough", "public", "private",
        "protected", "internal", "static", "final", "abstract", "virtual", "override",
        "synchronized", "volatile", "transient", "native", "strictfp", "throws",
        "throw", "catch", "switch", "case", "sizeof", "typedef", "template",
        "typename", "constexpr", "nullptr", "include", "define", "endif", "ifdef",
        "ifndef", "pragma", "using", "fun", "val", "object", "companion", "data",
        "sealed", "open", "suspend", "inline", "guard", "protocol", "extension",
        # Common primitive types & noisy identifiers
        "int", "int8", "int16", "int32", "int64", "uint", "uint8", "uint16", "uint32",
        "uint64", "float", "float32", "float64", "double", "char", "byte", "short",
        "long", "bool", "str", "usize", "isize", "vec", "list", "dict", "map", "set",
        "tuple", "optional", "result", "error", "err", "ok", "some", "ctx", "args",
        "kwargs", "init", "__init__", "main", "end", "do", "then", "begin", "rescue",
        "ensure", "elsif", "unless", "when", "require", "local",
    }
)

ALL_LEXICAL_STOPWORDS: FrozenSet[str] = NATURAL_LANGUAGE_STOPWORDS | PROGRAMMING_KEYWORD_STOPWORDS


# ── Code-Aware Identifier Splitting, Normalization & Stemming ────────────────

_RAW_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
_CAMEL_BOUNDARY_RE1 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_RE2 = re.compile(r"([a-z0-9])([A-Z])")
_ALPHA_NUM_BOUNDARY_RE = re.compile(r"([A-Za-z])([0-9])|([0-9])([A-Za-z])")
_BACKTICK_OR_QUOTE_RE = re.compile(r"`([^`]+)`|['\"]([A-Za-z_][A-Za-z0-9_.:/-]*)['\"]")


def split_identifier_subtokens(identifier: str) -> List[str]:
    """Split a compound code identifier (`camelCase`, `PascalCase`, `snake_case`, `kebab-case`, `path/to/file`) into lowercase sub-tokens.

    Examples:
        ``"verifyToken"`` -> ``["verify", "token"]``
        ``"parseHTTPResponse2"`` -> ``["parse", "http", "response", "2"]``
        ``"process_checkout_request"`` -> ``["process", "checkout", "request"]``
    """
    if not identifier:
        return []
    out: List[str] = []
    for raw_part in re.split(r"[^A-Za-z0-9]+", identifier):
        if not raw_part:
            continue
        step1 = _CAMEL_BOUNDARY_RE1.sub(r"\1_\2", raw_part)
        step2 = _CAMEL_BOUNDARY_RE2.sub(r"\1_\2", step1)
        step3 = _ALPHA_NUM_BOUNDARY_RE.sub(
            lambda m: f"{m.group(1) or m.group(3)}_{m.group(2) or m.group(4)}",
            step2,
        )
        for sub in step3.split("_"):
            low = sub.lower()
            if low:
                out.append(low)
    return out


def stem_token(token: str) -> str:
    """Lightweight, deterministic suffix stemmer tuned for software engineering vocabulary."""
    w = token.lower()
    if len(w) <= 3 or not w.isalpha():
        return w

    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ied") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ying") and len(w) > 5:
        return w[:-4] + "y"

    for suffix, replacement, min_stem in (
        ("ications", "icat", 4),
        ("ication", "icat", 4),
        ("izations", "iz", 4),
        ("ization", "iz", 4),
        ("isations", "is", 4),
        ("isation", "is", 4),
        ("ational", "at", 4),
        ("ations", "at", 4),
        ("ation", "at", 4),
        ("ators", "at", 4),
        ("ator", "at", 4),
        ("ating", "at", 4),
        ("ated", "at", 4),
        ("ates", "at", 4),
        ("ate", "at", 4),
        ("ements", "e", 4),
        ("ement", "e", 4),
        ("ments", "", 4),
        ("ment", "", 4),
        ("nesses", "", 4),
        ("ness", "", 4),
        ("ings", "", 4),
        ("ing", "", 4),
        ("ers", "", 4),
        ("er", "", 4),
        ("ors", "", 4),
        ("or", "", 4),
        ("ed", "", 4),
        ("es", "", 4),
        ("s", "", 4),
    ):
        if w.endswith(suffix) and len(w) - len(suffix) >= min_stem:
            stem = w[: -len(suffix)] + replacement
            if len(stem) >= 4 and stem[-1] == stem[-2] and stem[-1] not in "lsz":
                stem = stem[:-1]
            return stem

    return w


def tokenize_code_text(
    text: str,
    *,
    drop_stopwords: bool = True,
    include_stems: bool = True,
    include_compound_originals: bool = True,
) -> List[str]:
    """Tokenize source code, comments, or natural-language queries into normalized lexical terms."""
    if not text:
        return []

    tokens: List[str] = []
    for m in _RAW_TOKEN_RE.finditer(text):
        raw = m.group(0)
        low_raw = raw.lower()
        subtokens = split_identifier_subtokens(raw)

        is_compound = len(subtokens) > 1
        if is_compound and include_compound_originals:
            if low_raw not in ALL_LEXICAL_STOPWORDS or not drop_stopwords:
                tokens.append(low_raw)
                joined = "".join(subtokens)
                if joined != low_raw:
                    tokens.append(joined)

        for sub in subtokens:
            if len(sub) < 2 and not sub.isdigit():
                continue
            if drop_stopwords and sub in ALL_LEXICAL_STOPWORDS and not is_compound:
                continue
            if drop_stopwords and sub in PROGRAMMING_KEYWORD_STOPWORDS:
                continue
            tokens.append(sub)
            if include_stems:
                st = stem_token(sub)
                if st and st != sub and len(st) >= 3:
                    tokens.append(st)

    return tokens


def extract_comments_from_chunk(chunk_text: str, language: str) -> str:
    """Extract inline and block comments from a chunk's raw text across supported languages."""
    if not chunk_text:
        return ""
    lines = split_lines(chunk_text)
    scanned = scan_source_lines(lines, language)
    comment_parts: List[str] = []

    for sl in scanned:
        raw_s = sl.raw.strip()
        if not raw_s:
            continue
        if sl.is_comment:
            cleaned = re.sub(r"^(?:///|//!|/\*\*?|\*/|\*|//|#|--)\s?", "", raw_s).rstrip("*/").strip()
            if cleaned:
                comment_parts.append(cleaned)
        elif sl.clean != raw_s:
            for marker in ("//", "#", "--", "/*"):
                if marker in raw_s:
                    idx = raw_s.rfind(marker)
                    tail = raw_s[idx + len(marker) :].rstrip("*/").strip()
                    if tail and len(tail) > 2:
                        comment_parts.append(tail)
                    break

    return "\n".join(comment_parts)


# ── Configuration & Result Data Models ───────────────────────────────────────

FIELD_NAMES: Tuple[str, ...] = ("symbol", "signature", "docstring", "path", "identifiers", "code")


@dataclass(frozen=True)
class KeywordRetrieverConfig:
    """Configuration for multi-field BM25F lexical scoring and structural boosts."""

    k1: float = 1.5
    field_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "symbol": 6.0,
            "signature": 4.0,
            "docstring": 3.2,
            "path": 2.5,
            "identifiers": 2.2,
            "code": 1.0,
        }
    )
    field_b: Dict[str, float] = field(
        default_factory=lambda: {
            "symbol": 0.2,
            "signature": 0.4,
            "docstring": 0.5,
            "path": 0.3,
            "identifiers": 0.5,
            "code": 0.75,
        }
    )
    exact_symbol_case_boost: float = 35.0
    exact_symbol_lower_boost: float = 28.0
    partial_identifier_boost: float = 14.0
    file_path_match_boost: float = 18.0
    multi_term_coverage_boost: float = 15.0
    phrase_match_boost: float = 10.0
    complete_entity_tie_bonus: float = 2.0
    default_limit: int = 10
    max_limit: int = 100


@dataclass
class KeywordSearchHit:
    """One ranked chunk candidate returned by ``KeywordRetriever`` with full provenance."""

    chunk_id: str
    file_path: str
    language: str
    symbol_name: Optional[str]
    qualified_name: Optional[str]
    entity_id: str
    entity_kind: Optional[str]
    chunk_type: str
    strategy: str
    start_line: int
    end_line: int
    signature: Optional[str]
    text: str
    context_header: str
    parent_chunk_id: Optional[str]
    parses_standalone: bool
    score: float
    field_scores: Dict[str, float] = field(default_factory=dict)
    matched_terms: List[str] = field(default_factory=list)
    matched_fields: List[str] = field(default_factory=list)
    explanation: str = ""
    chunk: Optional[Chunk] = field(default=None, repr=False)

    def to_dict(self, include_text: bool = True) -> Dict[str, Any]:
        d = {
            "chunk_id": self.chunk_id,
            "file_path": self.file_path,
            "language": self.language,
            "symbol_name": self.symbol_name,
            "qualified_name": self.qualified_name,
            "entity_id": self.entity_id,
            "entity_kind": self.entity_kind,
            "chunk_type": self.chunk_type,
            "strategy": self.strategy,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "signature": self.signature,
            "context_header": self.context_header,
            "parent_chunk_id": self.parent_chunk_id,
            "parses_standalone": self.parses_standalone,
            "score": round(self.score, 4),
            "field_scores": {k: round(v, 4) for k, v in self.field_scores.items() if v > 0},
            "matched_terms": list(self.matched_terms),
            "matched_fields": list(self.matched_fields),
            "explanation": self.explanation,
        }
        if include_text:
            d["text"] = self.text
        return d

    def to_code_snippet(self) -> RetrievedCodeSnippet:
        """Convert this lexical hit directly into a ``RetrievedCodeSnippet`` for ``ContextBuilder``."""
        return RetrievedCodeSnippet(
            chunk_id=self.chunk_id,
            file_path=self.file_path,
            language=self.language,
            chunk_type=self.chunk_type,
            strategy=self.strategy,
            start_line=self.start_line,
            end_line=self.end_line,
            text=self.text,
            context_header=self.context_header,
            qualified_name=self.qualified_name,
            signature=self.signature,
            parent_chunk_id=self.parent_chunk_id,
            parses_standalone=self.parses_standalone,
            entity_ids=[self.entity_id] if self.entity_id else [],
            retrieval_reasons=[self.explanation or f"Keyword match (score={self.score:.2f})"],
            min_hop_distance=0,
            is_seed_chunk=True,
            is_primary_chunk=(self.chunk_type in ("function", "method", "class", "header")),
            relevance_score=round(self.score, 2),
        )


@dataclass
class KeywordRetrievalResult:
    """Output of executing a lexical query against ``KeywordRetriever``."""

    query: str
    normalized_terms: List[str]
    hits: List[KeywordSearchHit] = field(default_factory=list)
    total_chunks_indexed: int = 0
    total_candidates_scored: int = 0
    retrieval_time_ms: float = 0.0

    def to_dict(self, include_text: bool = True) -> Dict[str, Any]:
        return {
            "query": self.query,
            "normalized_terms": list(self.normalized_terms),
            "hits": [h.to_dict(include_text=include_text) for h in self.hits],
            "total_chunks_indexed": self.total_chunks_indexed,
            "total_candidates_scored": self.total_candidates_scored,
            "retrieval_time_ms": round(self.retrieval_time_ms, 3),
        }

    def to_code_snippets(self) -> List[RetrievedCodeSnippet]:
        """Convert all ranked hits to ``RetrievedCodeSnippet`` instances."""
        return [h.to_code_snippet() for h in self.hits]

    def pretty(self) -> str:
        lines = [
            f"Keyword Retrieval Result for: {self.query!r}",
            f"  Normalized Terms : {self.normalized_terms}",
            f"  Indexed Chunks   : {self.total_chunks_indexed} | Candidates Scored: {self.total_candidates_scored} | Time: {self.retrieval_time_ms:.2f} ms",
            f"  Top Hits ({len(self.hits)}):",
        ]
        for idx, h in enumerate(self.hits, start=1):
            lines.append(
                f"    {idx}. [{h.score:6.2f}] {h.chunk_id} ({h.file_path}:L{h.start_line}-L{h.end_line}, {h.language}) — {h.explanation}"
            )
        return "\n".join(lines)


# ── Internal Indexed Document Representation ─────────────────────────────────

@dataclass
class _IndexedChunkDoc:
    chunk_id: str
    file_path: str
    module_name: str
    language: str
    symbol_name: Optional[str]
    local_qualname: Optional[str]
    qualified_name: Optional[str]
    entity_id: str
    entity_kind: Optional[str]
    chunk_type: str
    strategy: str
    start_line: int
    end_line: int
    signature: Optional[str]
    docstring_and_comments: str
    text: str
    context_header: str
    parent_chunk_id: Optional[str]
    parses_standalone: bool
    chunk_ref: Optional[Chunk]
    field_tf: Dict[str, Counter[str]]
    field_len: Dict[str, int]
    exact_symbols: Set[str]
    lower_symbols: Set[str]
    symbol_subtokens: Set[str]
    exact_identifiers: Set[str]
    lower_identifiers: Set[str]


class KeywordRetriever:
    """Field-aware BM25F + structural lexical retriever over canonical code chunks."""

    def __init__(
        self,
        repository_index: Optional[RepositoryIndex] = None,
        chunks: Optional[Sequence[Chunk]] = None,
        memory_db: Optional[InMemoryGraphDB] = None,
        config: Optional[KeywordRetrieverConfig] = None,
    ) -> None:
        self.config = config or KeywordRetrieverConfig()
        self._docs: List[_IndexedChunkDoc] = []
        self._doc_by_chunk_id: Dict[str, _IndexedChunkDoc] = {}
        self._inverted_index: Dict[str, Set[int]] = collections.defaultdict(set)
        self._global_df: Counter[str] = collections.Counter()
        self._field_avgdl: Dict[str, float] = {f: 1.0 for f in FIELD_NAMES}

        if repository_index is not None:
            self.index_repository(repository_index)
        elif chunks is not None:
            self.index_chunks(chunks)
        elif memory_db is not None:
            self.index_memory_db(memory_db)

    @property
    def total_chunks(self) -> int:
        return len(self._docs)

    def index_repository(self, repo_index: RepositoryIndex) -> None:
        """Build the lexical index from a ``RepositoryIndex``, enriching chunks with entity/module docstrings."""
        entity_map: Dict[str, Entity] = repo_index.entity_map()
        module_by_id: Dict[str, ModuleInfo] = {m.id: m for m in repo_index.modules}
        self._build_from_chunks(repo_index.chunks, entity_map=entity_map, module_by_id=module_by_id)

    def index_chunks(
        self,
        chunks: Sequence[Chunk],
        entities: Optional[Sequence[Entity]] = None,
        modules: Optional[Sequence[ModuleInfo]] = None,
    ) -> None:
        """Build the lexical index directly from a sequence of ``Chunk`` objects."""
        entity_map = {e.id: e for e in (entities or ())}
        module_by_id = {m.id: m for m in (modules or ())}
        self._build_from_chunks(chunks, entity_map=entity_map, module_by_id=module_by_id)

    def index_memory_db(self, db: InMemoryGraphDB) -> None:
        """Build the lexical index from `:Chunk`, `:Entity`, and `:Module` nodes in ``InMemoryGraphDB``."""
        self._docs.clear()
        self._doc_by_chunk_id.clear()
        self._inverted_index.clear()
        self._global_df.clear()

        entity_props: Dict[str, Dict[str, Any]] = {}
        module_props: Dict[str, Dict[str, Any]] = {}
        chunk_nodes = []

        for node in db.nodes.values():
            if "Entity" in node.labels:
                entity_props[node.id] = node.properties
            elif "Module" in node.labels:
                module_props[node.id] = node.properties
            elif "Chunk" in node.labels:
                chunk_nodes.append(node)

        chunk_nodes.sort(key=lambda n: (n.properties.get("file_path", ""), int(n.properties.get("start_line") or 0)))

        for cnode in chunk_nodes:
            p = cnode.properties
            cid = cnode.id
            eid = p.get("entity_id", "")
            ent_p = entity_props.get(eid, {})
            mod_id = f"{p.get('file_path', '')}::<module>"
            mod_p = module_props.get(mod_id, {})

            parent_edges = [
                r.target_id for r in db._out_edges.get(cid, []) if r.rel_type == "PARENT_CHUNK"
            ]
            parent_id = parent_edges[0] if parent_edges else None

            qname = p.get("qualified_name") or ent_p.get("qualified_name")
            short_name = ent_p.get("name") or (qname.split(".")[-1] if qname else None)
            local_qualname = ent_p.get("local_qualname") or short_name
            sig = p.get("signature") or ent_p.get("signature")
            doc_str = ent_p.get("docstring") or (mod_p.get("docstring") if p.get("chunk_type") == "module_code" else "") or ""
            text = p.get("text", "")
            lang = p.get("language", "python")
            inline_comments = extract_comments_from_chunk(text, lang)
            combined_docs = "\n".join(x for x in (doc_str, inline_comments) if x)

            calls = list(ent_p.get("bases") or []) + list(ent_p.get("calls") or [])
            doc = self._create_indexed_doc(
                chunk_id=cid,
                file_path=p.get("file_path", ""),
                module_name=mod_p.get("module_name", ""),
                language=lang,
                symbol_name=short_name,
                local_qualname=local_qualname,
                qualified_name=qname,
                entity_id=eid,
                entity_kind=ent_p.get("kind"),
                chunk_type=p.get("chunk_type", "function"),
                strategy=p.get("strategy", "complete_entity"),
                start_line=int(p.get("start_line") or 1),
                end_line=int(p.get("end_line") or 1),
                signature=sig,
                enclosing_class=p.get("enclosing_class") or ent_p.get("enclosing_class"),
                enclosing_function=p.get("enclosing_function") or ent_p.get("enclosing_function"),
                bases=list(ent_p.get("bases") or []),
                calls=calls,
                docstring_and_comments=combined_docs,
                text=text,
                context_header=p.get("context_header", ""),
                parent_chunk_id=parent_id,
                parses_standalone=bool(p.get("parses_standalone", True)),
                chunk_ref=None,
            )
            self._register_doc(doc)

        self._finalize_index_stats()

    def _build_from_chunks(
        self,
        chunks: Sequence[Chunk],
        entity_map: Dict[str, Entity],
        module_by_id: Dict[str, ModuleInfo],
    ) -> None:
        self._docs.clear()
        self._doc_by_chunk_id.clear()
        self._inverted_index.clear()
        self._global_df.clear()

        for ch in chunks:
            ent = entity_map.get(ch.entity_id)
            mod = module_by_id.get(ch.entity_id) or module_by_id.get(f"{ch.file_path}::<module>")

            short_name = ent.name if ent else (ch.qualified_name.split(".")[-1] if ch.qualified_name else None)
            local_qname = ent.local_qualname if ent else short_name
            entity_kind = ch.metadata.entity_kind.value if ch.metadata.entity_kind else (ent.kind.value if ent else None)

            doc_parts: List[str] = []
            if ent and ent.docstring:
                doc_parts.append(ent.docstring)
            if mod and mod.docstring and ch.chunk_type.value == "module_code":
                doc_parts.append(mod.docstring)
            inline_comments = extract_comments_from_chunk(ch.text, ch.metadata.language)
            if inline_comments:
                doc_parts.append(inline_comments)

            extra_idents: List[str] = list(ch.metadata.calls) + list(ch.metadata.bases)
            for imp in ch.metadata.candidate_imports:
                if imp.bound_name:
                    extra_idents.append(imp.bound_name)
                if imp.module:
                    extra_idents.append(imp.module)
            for cdef in ch.metadata.contained_definitions:
                extra_idents.append(cdef.qualified_name)

            doc = self._create_indexed_doc(
                chunk_id=ch.id,
                file_path=ch.file_path,
                module_name=ch.metadata.module_name,
                language=ch.metadata.language,
                symbol_name=short_name,
                local_qualname=local_qname,
                qualified_name=ch.qualified_name,
                entity_id=ch.entity_id,
                entity_kind=entity_kind,
                chunk_type=ch.chunk_type.value,
                strategy=ch.metadata.strategy.value,
                start_line=ch.start_line,
                end_line=ch.end_line,
                signature=ch.metadata.signature,
                enclosing_class=ch.metadata.enclosing_class,
                enclosing_function=ch.metadata.enclosing_function,
                bases=list(ch.metadata.bases),
                calls=extra_idents,
                docstring_and_comments="\n".join(doc_parts),
                text=ch.text,
                context_header=ch.context_header,
                parent_chunk_id=ch.parent_id,
                parses_standalone=ch.metadata.parses_standalone,
                chunk_ref=ch,
            )
            self._register_doc(doc)

        self._finalize_index_stats()

    def _create_indexed_doc(
        self,
        *,
        chunk_id: str,
        file_path: str,
        module_name: str,
        language: str,
        symbol_name: Optional[str],
        local_qualname: Optional[str],
        qualified_name: Optional[str],
        entity_id: str,
        entity_kind: Optional[str],
        chunk_type: str,
        strategy: str,
        start_line: int,
        end_line: int,
        signature: Optional[str],
        enclosing_class: Optional[str],
        enclosing_function: Optional[str],
        bases: List[str],
        calls: List[str],
        docstring_and_comments: str,
        text: str,
        context_header: str,
        parent_chunk_id: Optional[str],
        parses_standalone: bool,
        chunk_ref: Optional[Chunk],
    ) -> _IndexedChunkDoc:
        symbol_text = " ".join(
            x for x in (symbol_name, local_qualname, qualified_name, enclosing_class, enclosing_function) if x
        )
        sig_text = " ".join(x for x in [signature or "", *bases] if x)
        path_text = f"{file_path} {module_name}"
        ident_text = " ".join(calls)

        field_raw = {
            "symbol": tokenize_code_text(symbol_text, drop_stopwords=False, include_stems=True),
            "signature": tokenize_code_text(sig_text, drop_stopwords=True, include_stems=True),
            "docstring": tokenize_code_text(docstring_and_comments, drop_stopwords=True, include_stems=True),
            "path": tokenize_code_text(path_text, drop_stopwords=False, include_stems=True),
            "identifiers": tokenize_code_text(ident_text, drop_stopwords=True, include_stems=True),
            "code": tokenize_code_text(text, drop_stopwords=True, include_stems=True),
        }

        field_tf: Dict[str, Counter[str]] = {f: collections.Counter(toks) for f, toks in field_raw.items()}
        field_len: Dict[str, int] = {f: max(1, len(toks)) for f, toks in field_raw.items()}

        exact_symbols: Set[str] = set()
        for s in (symbol_name, local_qualname, qualified_name):
            if s:
                exact_symbols.add(s)
                for part in s.split("."):
                    if part:
                        exact_symbols.add(part)
        lower_symbols = {s.lower() for s in exact_symbols}
        symbol_subtokens = set(split_identifier_subtokens(symbol_text))

        exact_identifiers: Set[str] = set(exact_symbols)
        for m in _RAW_TOKEN_RE.finditer(f"{sig_text} {ident_text} {text}"):
            tok = m.group(0)
            if tok.lower() not in PROGRAMMING_KEYWORD_STOPWORDS and len(tok) >= 2:
                exact_identifiers.add(tok)
        lower_identifiers = {i.lower() for i in exact_identifiers}

        return _IndexedChunkDoc(
            chunk_id=chunk_id,
            file_path=file_path,
            module_name=module_name,
            language=language,
            symbol_name=symbol_name,
            local_qualname=local_qualname,
            qualified_name=qualified_name,
            entity_id=entity_id,
            entity_kind=entity_kind,
            chunk_type=chunk_type,
            strategy=strategy,
            start_line=start_line,
            end_line=end_line,
            signature=signature,
            docstring_and_comments=docstring_and_comments,
            text=text,
            context_header=context_header,
            parent_chunk_id=parent_chunk_id,
            parses_standalone=parses_standalone,
            chunk_ref=chunk_ref,
            field_tf=field_tf,
            field_len=field_len,
            exact_symbols=exact_symbols,
            lower_symbols=lower_symbols,
            symbol_subtokens=symbol_subtokens,
            exact_identifiers=exact_identifiers,
            lower_identifiers=lower_identifiers,
        )

    def _register_doc(self, doc: _IndexedChunkDoc) -> None:
        doc_idx = len(self._docs)
        self._docs.append(doc)
        self._doc_by_chunk_id[doc.chunk_id] = doc

        all_doc_terms: Set[str] = set()
        for f in FIELD_NAMES:
            all_doc_terms.update(doc.field_tf[f].keys())
        for term in all_doc_terms:
            self._inverted_index[term].add(doc_idx)
            self._global_df[term] += 1

    def _finalize_index_stats(self) -> None:
        n = len(self._docs)
        if n == 0:
            self._field_avgdl = {f: 1.0 for f in FIELD_NAMES}
            return
        for f in FIELD_NAMES:
            total_len = sum(d.field_len[f] for d in self._docs)
            self._field_avgdl[f] = max(1.0, total_len / n)

    def search(
        self,
        query: str,
        limit: Optional[int] = None,
        *,
        language: Optional[str] = None,
        file_constraint: Optional[str] = None,
        chunk_types: Optional[Sequence[str]] = None,
        min_score: float = 0.0,
    ) -> KeywordRetrievalResult:
        """Search indexed chunks using field-aware BM25F and structural identifier boosts."""
        t0 = time.perf_counter()
        effective_limit = max(1, min(int(limit or self.config.default_limit), self.config.max_limit))

        if not isinstance(query, str) or not query.strip() or not self._docs:
            return KeywordRetrievalResult(
                query=query if isinstance(query, str) else "",
                normalized_terms=[],
                hits=[],
                total_chunks_indexed=len(self._docs),
                total_candidates_scored=0,
                retrieval_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        q_clean = query.strip()

        quoted_tokens: List[str] = []
        for m in _BACKTICK_OR_QUOTE_RE.finditer(q_clean):
            tok = (m.group(1) or m.group(2) or "").strip().rstrip("()")
            if tok:
                quoted_tokens.append(tok)

        raw_words = [m.group(0) for m in _RAW_TOKEN_RE.finditer(q_clean)]
        candidate_identifiers: List[str] = list(quoted_tokens)
        for rw in raw_words:
            low = rw.lower()
            if rw not in candidate_identifiers and (
                low not in ALL_LEXICAL_STOPWORDS or any(c.isupper() for c in rw[1:]) or "_" in rw
            ):
                candidate_identifiers.append(rw)

        query_terms = tokenize_code_text(q_clean, drop_stopwords=True, include_stems=True)
        unique_query_terms: List[str] = []
        for qt in query_terms:
            if qt not in unique_query_terms:
                unique_query_terms.append(qt)

        surface_concepts: List[str] = []
        for tok in tokenize_code_text(
            q_clean, drop_stopwords=True, include_stems=False, include_compound_originals=False
        ):
            if tok not in surface_concepts:
                surface_concepts.append(tok)

        if not unique_query_terms and not candidate_identifiers:
            return KeywordRetrievalResult(
                query=q_clean,
                normalized_terms=[],
                hits=[],
                total_chunks_indexed=len(self._docs),
                total_candidates_scored=0,
                retrieval_time_ms=(time.perf_counter() - t0) * 1000.0,
            )

        candidate_indices: Set[int] = set()
        for qt in unique_query_terms:
            candidate_indices.update(self._inverted_index.get(qt, ()))

        lower_cand_idents = [ci.lower() for ci in candidate_identifiers if len(ci) >= 3]
        for idx, doc in enumerate(self._docs):
            if idx in candidate_indices:
                continue
            for lci in lower_cand_idents:
                if (
                    lci in doc.lower_symbols
                    or lci in doc.file_path.lower()
                    or any(lci in sym for sym in doc.lower_symbols)
                    or any(lci in ident for ident in doc.lower_identifiers)
                ):
                    candidate_indices.add(idx)
                    break

        n_docs = len(self._docs)
        allowed_types = set(chunk_types) if chunk_types else None
        hits: List[KeywordSearchHit] = []

        for doc_idx in sorted(candidate_indices):
            doc = self._docs[doc_idx]

            if language and doc.language.lower() != language.lower():
                continue
            if file_constraint and doc.file_path != file_constraint and not doc.file_path.endswith(file_constraint):
                continue
            if allowed_types and doc.chunk_type not in allowed_types:
                continue

            hit = self._score_doc(
                doc=doc,
                n_docs=n_docs,
                unique_query_terms=unique_query_terms,
                surface_concepts=surface_concepts,
                candidate_identifiers=candidate_identifiers,
                raw_query=q_clean,
            )
            if hit is not None and hit.score > min_score:
                hits.append(hit)

        hits.sort(
            key=lambda h: (
                -round(h.score, 6),
                0 if h.strategy == "complete_entity" else 1,
                h.file_path,
                h.start_line,
            )
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(
            "KeywordRetriever query=%r terms=%s candidates=%d hits=%d ms=%.2f",
            q_clean,
            unique_query_terms,
            len(candidate_indices),
            min(len(hits), effective_limit),
            elapsed_ms,
        )

        return KeywordRetrievalResult(
            query=q_clean,
            normalized_terms=unique_query_terms,
            hits=hits[:effective_limit],
            total_chunks_indexed=n_docs,
            total_candidates_scored=len(candidate_indices),
            retrieval_time_ms=elapsed_ms,
        )

    def retrieve_snippets(
        self,
        query: str,
        limit: Optional[int] = None,
        **kwargs: Any,
    ) -> List[RetrievedCodeSnippet]:
        """Convenience method returning ranked ``RetrievedCodeSnippet`` objects directly."""
        return self.search(query, limit=limit, **kwargs).to_code_snippets()

    def _idf(self, term: str, n_docs: int) -> float:
        df = self._global_df.get(term, 0)
        if df <= 0:
            return 0.0
        return math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))

    def _score_doc(
        self,
        *,
        doc: _IndexedChunkDoc,
        n_docs: int,
        unique_query_terms: List[str],
        surface_concepts: List[str],
        candidate_identifiers: List[str],
        raw_query: str,
    ) -> Optional[KeywordSearchHit]:
        cfg = self.config
        field_scores: Dict[str, float] = {f: 0.0 for f in FIELD_NAMES}
        matched_terms: List[str] = []
        matched_fields_set: Set[str] = set()

        for term in unique_query_terms:
            idf = self._idf(term, n_docs)
            if idf <= 0.0:
                continue
            term_matched = False
            for f in FIELD_NAMES:
                tf = doc.field_tf[f].get(term, 0)
                if tf <= 0:
                    continue
                term_matched = True
                matched_fields_set.add(f)
                w_f = cfg.field_weights.get(f, 1.0)
                b_f = cfg.field_b.get(f, 0.5)
                dl = doc.field_len[f]
                avgdl = self._field_avgdl[f]
                norm_tf = (tf * (cfg.k1 + 1.0)) / (tf + cfg.k1 * (1.0 - b_f + b_f * (dl / avgdl)))
                field_scores[f] += w_f * idf * norm_tf
            if term_matched and term not in matched_terms:
                matched_terms.append(term)

        exact_sym_boost = 0.0
        partial_ident_boost = 0.0
        path_match_boost = 0.0

        for ident in candidate_identifiers:
            ident_low = ident.lower()
            if ident in doc.exact_symbols:
                exact_sym_boost = max(exact_sym_boost, cfg.exact_symbol_case_boost)
                matched_fields_set.add("symbol")
                if ident_low not in matched_terms:
                    matched_terms.append(ident)
            elif ident_low in doc.lower_symbols:
                exact_sym_boost = max(exact_sym_boost, cfg.exact_symbol_lower_boost)
                matched_fields_set.add("symbol")
                if ident_low not in matched_terms:
                    matched_terms.append(ident_low)
            elif ident in doc.exact_identifiers and (any(c.isupper() for c in ident[1:]) or "_" in ident):
                partial_ident_boost = max(partial_ident_boost, cfg.partial_identifier_boost * 1.15)
                matched_fields_set.add("identifiers")
                if ident not in matched_terms:
                    matched_terms.append(ident)
            elif len(ident_low) >= 3:
                if any(ident_low in sym for sym in doc.lower_symbols) or ident_low in doc.symbol_subtokens:
                    partial_ident_boost = max(partial_ident_boost, cfg.partial_identifier_boost)
                    matched_fields_set.add("symbol")
                    if ident_low not in matched_terms:
                        matched_terms.append(ident_low)
                elif any(ident_low in cid for cid in doc.lower_identifiers):
                    partial_ident_boost = max(partial_ident_boost, cfg.partial_identifier_boost * 0.65)
                    matched_fields_set.add("identifiers")
                    if ident_low not in matched_terms:
                        matched_terms.append(ident_low)

            if len(ident_low) >= 3 and (
                ident_low == doc.file_path.lower()
                or doc.file_path.lower().endswith("/" + ident_low)
                or ident_low == doc.module_name.lower()
            ):
                path_match_boost = max(path_match_boost, cfg.file_path_match_boost)
                matched_fields_set.add("path")
                if ident_low not in matched_terms:
                    matched_terms.append(ident_low)

        coverage_boost = 0.0
        if len(surface_concepts) >= 2:
            matched_concepts = 0
            for concept in surface_concepts:
                c_stem = stem_token(concept)
                if any(
                    doc.field_tf[f].get(concept, 0) > 0 or doc.field_tf[f].get(c_stem, 0) > 0
                    for f in FIELD_NAMES
                ) or any(concept in s for s in doc.lower_symbols):
                    matched_concepts += 1
            if matched_concepts >= 2:
                ratio = matched_concepts / len(surface_concepts)
                coverage_boost = (ratio ** 1.5) * cfg.multi_term_coverage_boost

        phrase_boost = 0.0
        if len(surface_concepts) >= 2:
            doc_and_sig_lower = f"{doc.docstring_and_comments} {doc.signature or ''}".lower()
            for i in range(len(surface_concepts) - 1):
                bigram = f"{surface_concepts[i]} {surface_concepts[i + 1]}"
                if bigram in doc_and_sig_lower:
                    phrase_boost = cfg.phrase_match_boost
                    matched_fields_set.add("docstring")
                    break

        base_bm25 = sum(field_scores.values())
        total_score = (
            base_bm25
            + exact_sym_boost
            + partial_ident_boost
            + path_match_boost
            + coverage_boost
            + phrase_boost
        )

        if total_score <= 0.0:
            return None

        tie_bonus = 0.0
        if doc.strategy == "complete_entity" or doc.chunk_type == "header":
            tie_bonus = cfg.complete_entity_tie_bonus
            total_score += tie_bonus

        field_scores["exact_symbol_boost"] = exact_sym_boost
        field_scores["partial_identifier_boost"] = partial_ident_boost
        field_scores["path_match_boost"] = path_match_boost
        field_scores["coverage_boost"] = coverage_boost
        field_scores["phrase_boost"] = phrase_boost
        field_scores["completeness_bonus"] = tie_bonus

        ordered_matched_fields = [f for f in FIELD_NAMES if f in matched_fields_set]
        explanation_parts: List[str] = []
        if exact_sym_boost > 0:
            explanation_parts.append(f"exact symbol match `{doc.qualified_name or doc.symbol_name}`")
        elif partial_ident_boost > 0:
            explanation_parts.append(f"identifier match in `{doc.qualified_name or doc.chunk_id}`")
        if ordered_matched_fields:
            explanation_parts.append(f"fields=[{', '.join(ordered_matched_fields)}]")
        if matched_terms:
            explanation_parts.append(f"terms={matched_terms[:6]}")

        return KeywordSearchHit(
            chunk_id=doc.chunk_id,
            file_path=doc.file_path,
            language=doc.language,
            symbol_name=doc.symbol_name,
            qualified_name=doc.qualified_name,
            entity_id=doc.entity_id,
            entity_kind=doc.entity_kind,
            chunk_type=doc.chunk_type,
            strategy=doc.strategy,
            start_line=doc.start_line,
            end_line=doc.end_line,
            signature=doc.signature,
            text=doc.text,
            context_header=doc.context_header,
            parent_chunk_id=doc.parent_chunk_id,
            parses_standalone=doc.parses_standalone,
            score=total_score,
            field_scores=field_scores,
            matched_terms=matched_terms,
            matched_fields=ordered_matched_fields,
            explanation="; ".join(explanation_parts),
            chunk=doc.chunk_ref,
        )
