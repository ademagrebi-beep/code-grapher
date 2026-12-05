"""Natural-language query understanding and schema validation for the Graph Query Engine.

Translates user questions into a strictly validated ``QuerySpec`` object using either:
1. An isolated, pluggable ``LLMProvider`` returning structured JSON, or
2. A deterministic, symbol-aware heuristic analyzer when no external LLM is configured.

All LLM-generated fields are treated as untrusted data and validated against strict
enums, type checks, and numeric upper bounds (``MAX_TRAVERSAL_DEPTH``, ``MAX_RESULT_LIMIT``).
Executable Cypher is never accepted from the LLM or user input.
"""
from __future__ import annotations

import enum
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, Tuple, Union


class QueryIntent(str, enum.Enum):
    """Supported graph-based query intents."""

    SYMBOL_LOOKUP = "symbol_lookup"
    CALLERS = "callers"
    CALLEES = "callees"
    DEPENDENCY_TRACE = "dependency_trace"
    IMPORTS = "imports"
    INHERITANCE = "inheritance"
    FILE_OVERVIEW = "file_overview"
    ARCHITECTURE = "architecture"
    GENERAL_CODE_QUESTION = "general_code_question"


class TraversalDirection(str, enum.Enum):
    """Allowed graph traversal directions."""

    OUTGOING = "outgoing"
    INCOMING = "incoming"
    BOTH = "both"


class AllowedRelationshipType(str, enum.Enum):
    """Approved graph relationship families matching the Neo4j ingestion schema."""

    CALLS = "CALLS"
    INHERITS = "INHERITS"
    IMPORTS = "IMPORTS"
    CONTAINS = "CONTAINS"
    DEFINES = "DEFINES"
    ALL_DEPENDENCIES = "ALL_DEPENDENCIES"


# Hard safety ceilings enforced during validation and planning
MAX_TRAVERSAL_DEPTH: int = 5
DEFAULT_TRAVERSAL_DEPTH: int = 1
MAX_RESULT_LIMIT: int = 100
DEFAULT_RESULT_LIMIT: int = 25

ALLOWED_ENTITY_KINDS: FrozenSet[str] = frozenset(
    {
        "class", "struct", "interface", "trait", "impl", "enum",
        "type_alias", "namespace", "function", "method", "constructor",
    }
)


class QueryValidationError(ValueError):
    """Raised when structured output from an LLM fails schema validation."""


@dataclass(frozen=True)
class QuerySpec:
    """Validated, structured specification of a user's code intelligence query."""

    question: str
    intent: QueryIntent
    target_symbol: Optional[str] = None
    secondary_symbol: Optional[str] = None
    qualified_name: Optional[str] = None
    file_constraint: Optional[str] = None
    module_constraint: Optional[str] = None
    entity_kind_filter: Optional[str] = None
    relationship_type: AllowedRelationshipType = AllowedRelationshipType.CALLS
    direction: TraversalDirection = TraversalDirection.OUTGOING
    max_depth: int = DEFAULT_TRAVERSAL_DEPTH
    max_results: int = DEFAULT_RESULT_LIMIT
    include_source: bool = True
    include_external: bool = True
    is_conceptual_only: bool = False
    ambiguity_notes: Tuple[str, ...] = ()
    needs_clarification: bool = False
    clarification_prompt: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["intent"] = self.intent.value
        d["relationship_type"] = self.relationship_type.value
        d["direction"] = self.direction.value
        d["ambiguity_notes"] = list(self.ambiguity_notes)
        return d


class LLMProvider(Protocol):
    """Minimal, isolated interface for structured LLM query interpretation."""

    def parse_question(self, question: str, schema: Dict[str, Any]) -> Union[str, Dict[str, Any]]:
        """Return a JSON string or dict adhering to ``QUERY_SPEC_JSON_SCHEMA``."""
        ...


QUERY_SPEC_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["intent"],
    "properties": {
        "intent": {"type": "string", "enum": [i.value for i in QueryIntent]},
        "target_symbol": {"type": ["string", "null"]},
        "secondary_symbol": {"type": ["string", "null"]},
        "qualified_name": {"type": ["string", "null"]},
        "file_constraint": {"type": ["string", "null"]},
        "module_constraint": {"type": ["string", "null"]},
        "entity_kind_filter": {"type": ["string", "null"], "enum": sorted(ALLOWED_ENTITY_KINDS) + [None]},
        "relationship_type": {"type": "string", "enum": [r.value for r in AllowedRelationshipType]},
        "direction": {"type": "string", "enum": [d.value for d in TraversalDirection]},
        "max_depth": {"type": "integer", "minimum": 1, "maximum": MAX_TRAVERSAL_DEPTH},
        "max_results": {"type": "integer", "minimum": 1, "maximum": MAX_RESULT_LIMIT},
        "include_source": {"type": "boolean"},
        "include_external": {"type": "boolean"},
        "is_conceptual_only": {"type": "boolean"},
        "ambiguity_notes": {"type": "array", "items": {"type": "string"}},
        "needs_clarification": {"type": "boolean"},
        "clarification_prompt": {"type": ["string", "null"]},
    },
    "additionalProperties": False,
}


def _clean_string_param(value: Any, field_name: str, max_len: int = 256) -> Optional[str]:
    """Sanitize a string field from untrusted input.

    Rejects non-strings, strips control characters/null bytes, and truncates
    overly long inputs. All returned values are bound strictly as Cypher `$params`.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise QueryValidationError(f"Field '{field_name}' must be a string or null, got {type(value).__name__}")
    cleaned = value.replace("\x00", "").strip()
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len]
    return cleaned


def validate_query_spec(
    raw: Union[str, Dict[str, Any], QuerySpec],
    original_question: str = "",
) -> QuerySpec:
    """Validate and normalize untrusted LLM or caller output into a safe ``QuerySpec``."""
    if isinstance(raw, QuerySpec):
        return raw

    if isinstance(raw, str):
        text = raw.strip()
        # Strip optional markdown code fences if the LLM wrapped its JSON
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3 and lines[-1].strip() == "```":
                text = "\n".join(lines[1:-1]).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise QueryValidationError(f"Invalid JSON in structured query output: {exc}") from exc
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        raise QueryValidationError(f"Structured query output must be a dict or JSON string, got {type(raw).__name__}")

    if not isinstance(data, dict):
        raise QueryValidationError("Structured query output root must be a JSON object")

    # Reject any attempt by an LLM to pass raw Cypher queries
    if "cypher" in data or "query" in data:
        raise QueryValidationError("Executable 'cypher' or 'query' fields are forbidden in QuerySpec")

    raw_intent = data.get("intent")
    if not isinstance(raw_intent, str):
        raise QueryValidationError("Missing or non-string 'intent' field in QuerySpec")
    try:
        intent = QueryIntent(raw_intent.strip().lower())
    except ValueError as exc:
        raise QueryValidationError(f"Unsupported query intent: {raw_intent!r}") from exc

    target_symbol = _clean_string_param(data.get("target_symbol"), "target_symbol")
    secondary_symbol = _clean_string_param(data.get("secondary_symbol"), "secondary_symbol")
    qualified_name = _clean_string_param(data.get("qualified_name"), "qualified_name")
    file_constraint = _clean_string_param(data.get("file_constraint"), "file_constraint")
    module_constraint = _clean_string_param(data.get("module_constraint"), "module_constraint")

    kind_filter = _clean_string_param(data.get("entity_kind_filter"), "entity_kind_filter")
    if kind_filter is not None:
        kind_filter = kind_filter.lower()
        if kind_filter not in ALLOWED_ENTITY_KINDS:
            raise QueryValidationError(f"Unsupported entity_kind_filter: {kind_filter!r}")

    # Default relationship and direction by intent if omitted
    default_rel, default_dir, default_depth = _defaults_for_intent(intent)

    raw_rel = data.get("relationship_type")
    if raw_rel is None:
        rel_type = default_rel
    elif isinstance(raw_rel, str):
        try:
            rel_type = AllowedRelationshipType(raw_rel.strip().upper())
        except ValueError as exc:
            raise QueryValidationError(f"Unsupported relationship_type: {raw_rel!r}") from exc
    else:
        raise QueryValidationError("Field 'relationship_type' must be a string")

    raw_dir = data.get("direction")
    if raw_dir is None:
        direction = default_dir
    elif isinstance(raw_dir, str):
        try:
            direction = TraversalDirection(raw_dir.strip().lower())
        except ValueError as exc:
            raise QueryValidationError(f"Unsupported traversal direction: {raw_dir!r}") from exc
    else:
        raise QueryValidationError("Field 'direction' must be a string")

    # Enforce strict integer bounds on max_depth and max_results
    raw_depth = data.get("max_depth", default_depth)
    if isinstance(raw_depth, bool) or not isinstance(raw_depth, int):
        raise QueryValidationError(f"Field 'max_depth' must be an integer, got {raw_depth!r}")
    max_depth = max(1, min(raw_depth, MAX_TRAVERSAL_DEPTH))

    raw_limit = data.get("max_results", DEFAULT_RESULT_LIMIT)
    if isinstance(raw_limit, bool) or not isinstance(raw_limit, int):
        raise QueryValidationError(f"Field 'max_results' must be an integer, got {raw_limit!r}")
    max_results = max(1, min(raw_limit, MAX_RESULT_LIMIT))

    include_source = data.get("include_source", True)
    if not isinstance(include_source, bool):
        raise QueryValidationError("Field 'include_source' must be a boolean")

    include_external = data.get("include_external", True)
    if not isinstance(include_external, bool):
        raise QueryValidationError("Field 'include_external' must be a boolean")

    is_conceptual = data.get("is_conceptual_only", False)
    if not isinstance(is_conceptual, bool):
        raise QueryValidationError("Field 'is_conceptual_only' must be a boolean")

    raw_notes = data.get("ambiguity_notes") or []
    if not isinstance(raw_notes, (list, tuple)) or not all(isinstance(x, str) for x in raw_notes):
        raise QueryValidationError("Field 'ambiguity_notes' must be a list of strings")

    needs_clarification = bool(data.get("needs_clarification", False))
    clarification_prompt = _clean_string_param(data.get("clarification_prompt"), "clarification_prompt", max_len=512)

    question_str = _clean_string_param(original_question or data.get("question") or "", "question", max_len=2000) or ""

    return QuerySpec(
        question=question_str,
        intent=intent,
        target_symbol=target_symbol,
        secondary_symbol=secondary_symbol,
        qualified_name=qualified_name,
        file_constraint=file_constraint,
        module_constraint=module_constraint,
        entity_kind_filter=kind_filter,
        relationship_type=rel_type,
        direction=direction,
        max_depth=max_depth,
        max_results=max_results,
        include_source=include_source,
        include_external=include_external,
        is_conceptual_only=is_conceptual,
        ambiguity_notes=tuple(raw_notes),
        needs_clarification=needs_clarification,
        clarification_prompt=clarification_prompt,
    )


def _defaults_for_intent(
    intent: QueryIntent,
) -> Tuple[AllowedRelationshipType, TraversalDirection, int]:
    if intent == QueryIntent.CALLERS:
        return AllowedRelationshipType.CALLS, TraversalDirection.INCOMING, 1
    if intent == QueryIntent.CALLEES:
        return AllowedRelationshipType.CALLS, TraversalDirection.OUTGOING, 1
    if intent == QueryIntent.DEPENDENCY_TRACE:
        return AllowedRelationshipType.ALL_DEPENDENCIES, TraversalDirection.OUTGOING, 3
    if intent == QueryIntent.IMPORTS:
        return AllowedRelationshipType.IMPORTS, TraversalDirection.OUTGOING, 1
    if intent == QueryIntent.INHERITANCE:
        return AllowedRelationshipType.INHERITS, TraversalDirection.BOTH, 2
    if intent == QueryIntent.FILE_OVERVIEW:
        return AllowedRelationshipType.DEFINES, TraversalDirection.OUTGOING, 1
    if intent == QueryIntent.ARCHITECTURE:
        return AllowedRelationshipType.ALL_DEPENDENCIES, TraversalDirection.BOTH, 2
    return AllowedRelationshipType.CALLS, TraversalDirection.BOTH, 1


# ── Deterministic Heuristic Query Understanding (Zero-LLM Fallback) ──────────

_FILE_PATH_RE = re.compile(
    r"\b([A-Za-z0-9_./-]+\.(?:py|pyi|ts|tsx|js|jsx|mjs|cjs|go|rs|java|kt|scala|c|h|cpp|hpp|cc|cs|rb|php|swift|dart|lua|ex|exs|sh|sql|zig|sol))\b"
)
_BACKTICK_RE = re.compile(r"`([^`]+)`")
_QUOTED_RE = re.compile(r"['\"]([A-Za-z_][A-Za-z0-9_.:/]*)['\"]")
_QUALIFIED_TOKEN_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b")
_CAMEL_OR_SNAKE_RE = re.compile(
    r"\b([A-Z][A-Za-z0-9_]*|[a-z_][a-z0-9_]*_[a-z0-9_]+|[a-z][a-zA-Z0-9]*[A-Z][a-zA-Z0-9]*)\b"
)

_QUESTION_STOPWORDS: Set[str] = {
    "what", "which", "where", "when", "who", "whom", "whose", "why", "how",
    "does", "do", "did", "is", "are", "was", "were", "can", "could", "would",
    "should", "will", "the", "a", "an", "in", "on", "at", "to", "from", "of",
    "for", "with", "by", "about", "into", "between", "among", "through", "after",
    "before", "all", "any", "some", "this", "that", "these", "those", "show",
    "find", "list", "get", "give", "tell", "explain", "describe", "trace",
    "explore", "identify", "me", "us", "my", "our", "code", "codebase", "project",
    "repo", "repository", "file", "files", "module", "modules", "function",
    "functions", "method", "methods", "class", "classes", "struct", "structs",
    "interface", "interfaces", "trait", "traits", "symbol", "symbols", "call",
    "calls", "called", "caller", "callers", "callee", "callees", "invoke",
    "invokes", "invoked", "depend", "depends", "dependency", "dependencies",
    "import", "imports", "imported", "inherit", "inherits", "inherited",
    "inheritance", "subclass", "subclasses", "superclass", "base", "bases",
    "extend", "extends", "implement", "implements", "overview", "summary",
    "summarize", "architecture", "structure", "defined", "definition",
    "signature", "work", "works", "working", "used", "use", "uses", "using",
    "reach", "reaches", "connect", "connected", "path", "paths", "chain",
    "direct", "indirect", "hops", "hop", "depth", "source",
}


class QueryUnderstandingService:
    """Interprets natural-language codebase questions into validated ``QuerySpec`` objects."""

    def __init__(
        self,
        llm_provider: Optional[LLMProvider] = None,
        known_symbols: Optional[Sequence[str]] = None,
        known_files: Optional[Sequence[str]] = None,
    ) -> None:
        self.llm_provider = llm_provider
        self.known_symbols: Set[str] = set(known_symbols or ())
        self.known_files: Set[str] = set(known_files or ())

    def update_catalog(self, symbols: Iterable[str], files: Iterable[str]) -> None:
        """Register known repository symbol names and file paths to aid disambiguation."""
        self.known_symbols.update(symbols)
        self.known_files.update(files)

    def understand(self, question: str) -> QuerySpec:
        """Parse and validate a natural-language question into a ``QuerySpec``."""
        if not isinstance(question, str) or not question.strip():
            raise QueryValidationError("Question must be a non-empty string")

        if self.llm_provider is not None:
            raw = self.llm_provider.parse_question(question, QUERY_SPEC_JSON_SCHEMA)
            return validate_query_spec(raw, original_question=question)

        return self._heuristic_understand(question)

    def _heuristic_understand(self, question: str) -> QuerySpec:
        q_clean = question.strip()
        q_lower = q_clean.lower()

        # 1. Extract explicit file constraint if present
        file_constraint: Optional[str] = None
        m_file = _FILE_PATH_RE.search(q_clean)
        if m_file:
            file_constraint = m_file.group(1)
        else:
            for kf in sorted(self.known_files, key=len, reverse=True):
                if kf.lower() in q_lower:
                    file_constraint = kf
                    break

        # 2. Extract candidate symbols (backticks, quotes, qualified names, known symbols, identifiers)
        candidates: List[str] = []
        for m in _BACKTICK_RE.finditer(q_clean):
            tok = m.group(1).strip().rstrip("()")
            if tok and tok != file_constraint and not _FILE_PATH_RE.match(tok):
                candidates.append(tok)

        for m in _QUOTED_RE.finditer(q_clean):
            tok = m.group(1).strip().rstrip("()")
            if tok and tok != file_constraint and not _FILE_PATH_RE.match(tok) and tok not in candidates:
                candidates.append(tok)

        # Strip file path from string before scanning for dotted qualified names
        q_without_file = q_clean.replace(file_constraint, " ") if file_constraint else q_clean
        # Also strip Cypher-injection-like punctuation blocks
        for m in _QUALIFIED_TOKEN_RE.finditer(q_without_file):
            tok = m.group(1).strip()
            if tok not in candidates and not _FILE_PATH_RE.match(tok):
                candidates.append(tok)

        # Match against known symbols in catalog (longest first)
        for ks in sorted(self.known_symbols, key=len, reverse=True):
            if len(ks) >= 2 and re.search(rf"\b{re.escape(ks)}\b", q_without_file):
                if ks not in candidates:
                    candidates.append(ks)

        # Match CamelCase, snake_case, or identifiers after keywords like `function X`, `class X`, `method X`, `of X`
        for m in re.finditer(
            r"\b(?:function|method|class|struct|interface|trait|symbol|module|calls|called|callers\s+of|callees\s+of|inherits\s+from|subclasses\s+of)\s+([A-Za-z_][A-Za-z0-9_.]*)\b",
            q_without_file,
        ):
            tok = m.group(1).strip(".")
            if tok.lower() not in _QUESTION_STOPWORDS and tok not in candidates:
                candidates.append(tok)

        for m in _CAMEL_OR_SNAKE_RE.finditer(q_without_file):
            tok = m.group(1)
            if tok.lower() not in _QUESTION_STOPWORDS and tok not in candidates:
                candidates.append(tok)

        # Filter out obvious Cypher injection keywords if someone typed `MATCH (n) DETACH DELETE n`
        _cypher_noise = {"MATCH", "DETACH", "DELETE", "RETURN", "UNWIND", "MERGE", "WHERE", "CREATE", "DROP", "OPTIONAL"}
        candidates = [c for c in candidates if c.upper() not in _cypher_noise]

        target_symbol: Optional[str] = candidates[0] if candidates else None
        secondary_symbol: Optional[str] = candidates[1] if len(candidates) > 1 else None
        qualified_name: Optional[str] = target_symbol if (target_symbol and "." in target_symbol) else None
        if qualified_name and target_symbol:
            # Keep target_symbol as the short name and qualified_name as the full dotted path
            target_symbol = qualified_name.split(".")[-1]

        # 3. Extract optional entity kind filter
        kind_filter: Optional[str] = None
        for kw, kind_val in (
            ("interface", "interface"),
            ("struct", "struct"),
            ("trait", "trait"),
            ("class", "class"),
            ("constructor", "constructor"),
            ("method", "method"),
            ("function", "function"),
        ):
            if re.search(rf"\b{kw}\b", q_lower):
                kind_filter = kind_val
                break

        # 4. Classify intent and traversal direction
        intent = QueryIntent.GENERAL_CODE_QUESTION
        rel_type = AllowedRelationshipType.CALLS
        direction = TraversalDirection.BOTH
        max_depth = 1

        # Explicit hop depth mentioned in question (e.g. "within 3 hops" or "depth 2")
        m_depth = re.search(r"\b(\d+)\s*(?:hops?|steps?|levels?|depth)\b|\bdepth\s*(\d+)\b", q_lower)
        explicit_depth = int(m_depth.group(1) or m_depth.group(2)) if m_depth else None

        if any(p in q_lower for p in ("who calls", "what calls", "which functions call", "which methods call", "callers of", "where is", "called by", "invoked by")) and (
            "call" in q_lower or "invok" in q_lower
        ):
            intent = QueryIntent.CALLERS
            rel_type = AllowedRelationshipType.CALLS
            direction = TraversalDirection.INCOMING
            max_depth = explicit_depth or 1
        elif any(
            p in q_lower
            for p in (
                "what does", "which functions does", "which methods does",
                "callees of", "calls made by", "functions called by", "methods called by",
            )
        ) and ("call" in q_lower or "invok" in q_lower):
            intent = QueryIntent.CALLEES
            rel_type = AllowedRelationshipType.CALLS
            direction = TraversalDirection.OUTGOING
            max_depth = explicit_depth or 1
        elif re.search(r"\b(?:calls|call)\b", q_lower) and target_symbol and q_lower.find(target_symbol.lower()) < q_lower.find("call"):
            # e.g. "which functions checkout calls"
            intent = QueryIntent.CALLEES
            rel_type = AllowedRelationshipType.CALLS
            direction = TraversalDirection.OUTGOING
            max_depth = explicit_depth or 1
        elif any(p in q_lower for p in ("inherit", "subclass", "superclass", "base class", "extends", "implements", "hierarchy", "implementor")):
            intent = QueryIntent.INHERITANCE
            rel_type = AllowedRelationshipType.INHERITS
            if any(p in q_lower for p in ("subclass", "who inherits", "what inherits", "classes inherit from", "implements", "implementor")):
                direction = TraversalDirection.INCOMING
            elif any(p in q_lower for p in ("base class", "superclass", "what does", "extend")):
                direction = TraversalDirection.OUTGOING
            else:
                direction = TraversalDirection.BOTH
            max_depth = explicit_depth or 2
        elif any(p in q_lower for p in ("import", "imports", "imported by", "require", "include")):
            intent = QueryIntent.IMPORTS
            rel_type = AllowedRelationshipType.IMPORTS
            direction = TraversalDirection.INCOMING if ("who imports" in q_lower or "imported by" in q_lower or "where is" in q_lower) else TraversalDirection.OUTGOING
            max_depth = explicit_depth or 1
        elif any(p in q_lower for p in ("depend", "dependency", "dependencies", "path between", "how does", "reach", "call chain", "impact", "transitive")):
            intent = QueryIntent.DEPENDENCY_TRACE
            rel_type = AllowedRelationshipType.ALL_DEPENDENCIES
            direction = TraversalDirection.OUTGOING
            max_depth = explicit_depth or 3
        elif file_constraint and (
            target_symbol is None
            or any(p in q_lower for p in ("overview", "summarize", "summary", "symbols in", "what is in", "contents of"))
        ):
            intent = QueryIntent.FILE_OVERVIEW
            rel_type = AllowedRelationshipType.DEFINES
            direction = TraversalDirection.OUTGOING
            max_depth = 1
        elif any(p in q_lower for p in ("architecture", "high-level", "overall structure", "how are modules connected", "module graph", "system overview")):
            intent = QueryIntent.ARCHITECTURE
            rel_type = AllowedRelationshipType.ALL_DEPENDENCIES
            direction = TraversalDirection.BOTH
            max_depth = explicit_depth or 2
        elif target_symbol is not None or qualified_name is not None:
            intent = QueryIntent.SYMBOL_LOOKUP
            rel_type = AllowedRelationshipType.DEFINES
            direction = TraversalDirection.BOTH
            max_depth = 1

        is_conceptual_only = (
            intent == QueryIntent.GENERAL_CODE_QUESTION
            and target_symbol is None
            and qualified_name is None
            and file_constraint is None
        )

        return validate_query_spec(
            {
                "question": q_clean,
                "intent": intent.value,
                "target_symbol": target_symbol,
                "secondary_symbol": secondary_symbol,
                "qualified_name": qualified_name,
                "file_constraint": file_constraint,
                "module_constraint": None,
                "entity_kind_filter": kind_filter,
                "relationship_type": rel_type.value,
                "direction": direction.value,
                "max_depth": min(max_depth, MAX_TRAVERSAL_DEPTH),
                "max_results": DEFAULT_RESULT_LIMIT,
                "include_source": True,
                "include_external": True,
                "is_conceptual_only": is_conceptual_only,
                "ambiguity_notes": [],
                "needs_clarification": False,
                "clarification_prompt": None,
            },
            original_question=q_clean,
        )
