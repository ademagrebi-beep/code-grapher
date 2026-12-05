"""Syntax-aware parsing for Python (via `ast`) and 20+ languages (via lexical/structural scanner).

Extracts definitions (`Entity`), imports (`ImportInfo`), statement boundaries,
and Graph RAG relationships (`bases` for inheritance/implementation and `calls`
for function/method invocations) in a single pass.
"""
from __future__ import annotations

import ast
import hashlib
import os
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Set, Tuple

from .config import EXTENSION_TO_LANGUAGE
from .models import (
    Entity,
    EntityKind,
    ImportInfo,
    ModuleInfo,
    ParsedModule,
    StmtSpan,
)

_DEF_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")
_ELIF_RE = re.compile(r"\s*elif\b")
_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
_CALL_RE = re.compile(
    r"\b((?:(?:this|self|super)\.)?[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*|::[A-Za-z_][A-Za-z0-9_]*)?)\s*\("
)
_SHELL_CMD_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_-]*)\b")

_NON_CALL_KEYWORDS: Set[str] = {
    "if", "else", "elif", "for", "while", "switch", "case", "catch", "return",
    "sizeof", "alignof", "typeof", "decltype", "new", "delete", "throw", "await",
    "yield", "synchronized", "using", "lock", "fixed", "checked", "unchecked",
    "when", "match", "func", "fn", "function", "def", "class", "struct", "enum",
    "interface", "trait", "impl", "macro_rules", "pub", "where", "require",
}

_SHELL_BUILTINS: Set[str] = {
    "if", "then", "else", "elif", "fi", "for", "in", "do", "done", "while",
    "until", "case", "esac", "function", "return", "exit", "local", "export",
    "readonly", "declare", "typeset", "unset", "set", "shift", "echo", "printf",
    "cd", "pwd", "test", "true", "false", "source", "eval", "exec", "trap",
}

_PYTHON_BUILTINS_SKIP: Set[str] = {
    "len", "range", "enumerate", "zip", "map", "filter", "sorted", "reversed",
    "min", "max", "sum", "abs", "all", "any", "bool", "int", "float", "str",
    "bytes", "list", "tuple", "set", "frozenset", "dict", "type", "isinstance",
    "issubclass", "getattr", "setattr", "hasattr", "delattr", "print", "repr",
    "super", "iter", "next", "ord", "chr", "hex", "oct", "bin", "round", "pow",
}

_CLAUSE_HEADER_RE = re.compile(
    r"^\s*(?:\}\s*)?(?:else\b|elif\b|except\b|catch\b|finally\b|case\b|default\s*:)"
)

_CONTAINER_KINDS: Set[EntityKind] = {
    EntityKind.CLASS,
    EntityKind.STRUCT,
    EntityKind.INTERFACE,
    EntityKind.TRAIT,
    EntityKind.IMPL,
    EntityKind.ENUM,
    EntityKind.NAMESPACE,
}


def split_lines(source: str) -> List[str]:
    """Split into lines keeping line endings, using the *same* rules as ``ast``."""
    return _LINE_RE.findall(source)


def detect_language(file_path: str, source: str = "") -> str:
    """Detect canonical language name from file extension or shebang line."""
    lower = file_path.lower()
    _, ext = os.path.splitext(lower)
    if ext in EXTENSION_TO_LANGUAGE:
        return EXTENSION_TO_LANGUAGE[ext]
    if source.startswith("#!"):
        first_line = source.splitlines()[0].lower()
        for token, lang in (
            ("python", "python"),
            ("node", "javascript"),
            ("deno", "typescript"),
            ("ts-node", "typescript"),
            ("ruby", "ruby"),
            ("php", "php"),
            ("bash", "shell"),
            ("zsh", "shell"),
            ("sh", "shell"),
            ("lua", "lua"),
            ("elixir", "elixir"),
        ):
            if token in first_line:
                return lang
    return "text"


def module_name_from_path(file_path: str, source_roots: Tuple[str, ...] = ()) -> str:
    """``pkg/sub/mod.py`` -> ``pkg.sub.mod``; ``src/api/auth.ts`` -> ``api.auth``."""
    parts = file_path.split("/")
    for root in sorted(source_roots, key=len, reverse=True):
        root_parts = [p for p in root.strip("/").split("/") if p]
        if root_parts and parts[: len(root_parts)] == root_parts and len(parts) > len(root_parts):
            parts = parts[len(root_parts) :]
            break
    if parts:
        stem, ext = os.path.splitext(parts[-1])
        if ext in EXTENSION_TO_LANGUAGE:
            parts[-1] = stem
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(p for p in parts if p)


def parse_source(
    source: str,
    file_path: str,
    module_name: str = "",
    language: Optional[str] = None,
) -> ParsedModule:
    """Parse one source file in any supported language. Never raises on syntax errors."""
    lang = language or detect_language(file_path, source)
    if lang != "python":
        return parse_polyglot_source(source, file_path, module_name, lang)

    lines = split_lines(source)
    info = ModuleInfo(
        id=f"{file_path}::<module>",
        file_path=file_path,
        module_name=module_name,
        line_count=len(lines),
        content_hash=hashlib.sha256(source.encode("utf-8", "surrogatepass")).hexdigest(),
        language="python",
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree = ast.parse(source, filename=file_path)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        info.status = "syntax_error"
        lineno = getattr(exc, "lineno", None)
        msg = getattr(exc, "msg", None) or str(exc)
        info.error = f"{type(exc).__name__}: {msg}" + (f" (line {lineno})" if lineno else "")
        return ParsedModule(info, [], lines, [], [], {})

    builder = _PythonBuilder(file_path, module_name, info.id, lines)
    module_body: List[StmtSpan] = []
    builder.visit_stmts(tree.body, None, 0, True, module_body)

    doc = ast.get_docstring(tree)
    if doc is not None and tree.body:
        first = tree.body[0]
        info.docstring = doc
        info.docstring_range = (first.lineno, first.end_lineno or first.lineno)

    name_lines: Dict[str, List[int]] = defaultdict(list)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            name_lines[node.id].append(node.lineno)
    for v in name_lines.values():
        v.sort()

    protected_headers = [
        idx
        for idx, ln in enumerate(lines, start=1)
        if not ln.lstrip().startswith("#") and _CLAUSE_HEADER_RE.match(ln)
    ]

    entities = sorted(builder.entities, key=lambda e: (e.start_line, -e.end_line))
    info.imports = builder.imports
    info.entity_ids = [e.id for e in entities]
    return ParsedModule(
        info=info,
        entities=entities,
        lines=lines,
        module_body=module_body,
        stmt_starts=sorted(builder.starts.items()),
        name_lines=dict(name_lines),
        protected_headers=protected_headers,
    )


# ── Python AST Helpers ───────────────────────────────────────────────────────

def _stmt_start(node: ast.stmt) -> int:
    if isinstance(node, _DEF_NODES) and node.decorator_list:
        return min(min(d.lineno for d in node.decorator_list), node.lineno)
    return node.lineno


def _nested_stmt_lists(stmt: ast.stmt) -> Iterator[List[ast.stmt]]:
    for _, value in ast.iter_fields(stmt):
        if not isinstance(value, list) or not value:
            continue
        if all(isinstance(v, ast.stmt) for v in value):
            yield value
        else:
            for v in value:
                body = getattr(v, "body", None)
                if isinstance(v, ast.AST) and not isinstance(v, ast.expr) and isinstance(body, list):
                    yield body


def _type_params(node: ast.AST) -> str:
    params = getattr(node, "type_params", None) or []
    return "[" + ", ".join(ast.unparse(p) for p in params) + "]" if params else ""


def _signature(node: ast.AST) -> str:
    if isinstance(node, ast.ClassDef):
        args = [ast.unparse(b) for b in node.bases]
        args += [f"{k.arg}={ast.unparse(k.value)}" if k.arg else f"**{ast.unparse(k.value)}" for k in node.keywords]
        return f"class {node.name}{_type_params(node)}" + (f"({', '.join(args)})" if args else "")
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    sig = f"{prefix} {node.name}{_type_params(node)}({ast.unparse(node.args)})"
    if node.returns is not None:
        sig += f" -> {ast.unparse(node.returns)}"
    return sig


def _extract_python_calls(node: ast.AST) -> List[str]:
    calls: List[str] = []
    seen: Set[str] = set()

    def _walk(cur: ast.AST, is_root: bool = False) -> None:
        if not is_root and isinstance(cur, _DEF_NODES):
            return
        if isinstance(cur, ast.Call):
            target = _call_target_name(cur.func)
            if target and target not in _PYTHON_BUILTINS_SKIP and target not in seen:
                seen.add(target)
                calls.append(target)
        for child in ast.iter_child_nodes(cur):
            _walk(child, False)

    _walk(node, True)
    return calls


def _call_target_name(func_node: ast.expr) -> Optional[str]:
    if isinstance(func_node, ast.Name):
        return func_node.id
    if isinstance(func_node, ast.Attribute):
        parts: List[str] = [func_node.attr]
        cur = func_node.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
            return ".".join(reversed(parts))
        return func_node.attr
    return None


class _PythonBuilder:
    def __init__(self, file_path: str, module_name: str, module_id: str, lines: List[str]) -> None:
        self.file_path = file_path
        self.module_name = module_name
        self.module_id = module_id
        self.lines = lines
        self.entities: List[Entity] = []
        self.imports: List[ImportInfo] = []
        self.starts: Dict[int, int] = {}
        self._occurrences: Dict[str, int] = defaultdict(int)

    def visit_stmts(
        self,
        stmts: List[ast.stmt],
        owner: Optional[Entity],
        depth: int,
        direct: bool,
        spans: Optional[List[StmtSpan]],
    ) -> None:
        for st in stmts:
            start = _stmt_start(st)
            self._note_start(start, depth, st)
            end = st.end_lineno or st.lineno
            if isinstance(st, _DEF_NODES):
                ent = self._make_entity(st, owner, direct)
                if spans is not None:
                    spans.append(StmtSpan(start, end, ent.id))
                body_spans: List[StmtSpan] = []
                self.visit_stmts(st.body, ent, depth + 1, True, body_spans)
                self._finish_header(st, ent, body_spans)
                continue
            if spans is not None:
                spans.append(StmtSpan(start, end, None))
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                self._add_imports(st, owner, direct)
            for nested in _nested_stmt_lists(st):
                self.visit_stmts(nested, owner, depth + 1, False, None)

    def _note_start(self, line: int, depth: int, st: ast.stmt) -> None:
        if isinstance(st, ast.If) and 0 < line <= len(self.lines) and _ELIF_RE.match(self.lines[line - 1]):
            return
        prev = self.starts.get(line)
        self.starts[line] = depth if prev is None else min(prev, depth)

    def _add_imports(self, st: ast.stmt, owner: Optional[Entity], direct: bool) -> None:
        scope = owner.id if owner else None
        end = st.end_lineno or st.lineno
        if isinstance(st, ast.Import):
            for a in st.names:
                self.imports.append(
                    ImportInfo(
                        module=a.name,
                        name=None,
                        asname=a.asname,
                        level=0,
                        is_from=False,
                        line=st.lineno,
                        end_line=end,
                        scope=scope,
                        conditional=not direct,
                        bound_name=a.asname or a.name.split(".")[0],
                    )
                )
        elif isinstance(st, ast.ImportFrom):
            for a in st.names:
                self.imports.append(
                    ImportInfo(
                        module=st.module,
                        name=a.name,
                        asname=a.asname,
                        level=st.level,
                        is_from=True,
                        line=st.lineno,
                        end_line=end,
                        scope=scope,
                        conditional=not direct,
                        bound_name=None if a.name == "*" else (a.asname or a.name),
                    )
                )

    def _make_entity(self, node: ast.AST, owner: Optional[Entity], direct: bool) -> Entity:
        assert isinstance(node, _DEF_NODES)
        if isinstance(node, ast.ClassDef):
            kind = EntityKind.CLASS
            bases = [ast.unparse(b) for b in node.bases]
        elif owner is not None and owner.kind is EntityKind.CLASS:
            kind = EntityKind.METHOD
            bases = []
        else:
            kind = EntityKind.FUNCTION
            bases = []
        local = f"{owner.local_qualname}.{node.name}" if owner else node.name
        self._occurrences[local] += 1
        n = self._occurrences[local]
        eid = f"{self.file_path}::{local}" + (f"#{n}" if n > 1 else "")
        qualified = f"{self.module_name}.{local}" if self.module_name else local
        if owner is None:
            enc_class = enc_func = None
        else:
            enc_class = owner.qualified_name if owner.kind is EntityKind.CLASS else owner.enclosing_class
            enc_func = owner.qualified_name if owner.kind is not EntityKind.CLASS else owner.enclosing_function
        doc = ast.get_docstring(node)
        doc_range = None
        if doc is not None:
            first = node.body[0]
            doc_range = (first.lineno, first.end_lineno or first.lineno)
        calls = _extract_python_calls(node)
        ent = Entity(
            id=eid,
            kind=kind,
            name=node.name,
            local_qualname=local,
            qualified_name=qualified,
            file_path=self.file_path,
            start_line=_stmt_start(node),
            end_line=node.end_lineno or node.lineno,
            def_line=node.lineno,
            header_end_line=node.lineno,
            signature=_signature(node),
            decorators=[ast.unparse(d) for d in node.decorator_list],
            is_async=isinstance(node, ast.AsyncFunctionDef),
            docstring=doc,
            docstring_range=doc_range,
            parent_entity_id=owner.id if owner else self.module_id,
            enclosing_class=enc_class,
            enclosing_function=enc_func,
            direct=direct,
            language="python",
            bases=bases,
            calls=calls,
        )
        self.entities.append(ent)
        return ent

    def _finish_header(self, node: ast.AST, ent: Entity, body_spans: List[StmtSpan]) -> None:
        assert isinstance(node, _DEF_NODES)
        if isinstance(node, ast.ClassDef):
            parts: List[ast.AST] = [*node.bases, *(k.value for k in node.keywords)]
        else:
            parts = [node.args] + ([node.returns] if node.returns is not None else [])
        parts += list(getattr(node, "type_params", None) or [])
        header_end = ent.def_line
        for part in parts:
            for sub in ast.walk(part):
                end = getattr(sub, "end_lineno", None)
                if end:
                    header_end = max(header_end, end)
        if ent.docstring_range:
            header_end = max(header_end, ent.docstring_range[1])
        elif body_spans:
            header_end = max(header_end, body_spans[0].start_line - 1)
        i = 0
        while i < len(body_spans) and body_spans[i].start_line <= header_end:
            header_end = max(header_end, body_spans[i].end_line)
            i += 1
        ent.header_end_line = min(header_end, ent.end_line)
        ent.body = body_spans[i:]


# ── Multi-Language Lexical Scanner & Structural Parser ───────────────────────

@dataclass
class ScannedLine:
    lineno: int
    raw: str
    clean: str
    brace_before: int
    brace_after: int
    paren_before: int
    paren_after: int
    indent: int
    is_blank: bool
    is_comment: bool
    is_decorator: bool
    is_clause_header: bool
    has_open_brace: bool = False


def scan_source_lines(lines: List[str], language: str) -> List[ScannedLine]:
    """Scan lines lexically, tracking strings, comments, braces `{}`, and parens `()`."""
    hash_comments = language in {"python", "ruby", "shell", "elixir", "php"}
    slash_comments = language not in {"python", "ruby", "shell", "elixir", "sql", "lua"}
    dash_comments = language in {"sql", "lua"}
    block_comments = language not in {"python", "ruby", "shell", "elixir"}

    in_block_comment = False
    in_string: Optional[str] = None
    brace_depth = 0
    paren_depth = 0

    scanned: List[ScannedLine] = []

    for idx, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        indent = len(raw) - len(raw.lstrip())
        b_before = brace_depth
        p_before = paren_depth

        if not stripped:
            scanned.append(
                ScannedLine(
                    lineno=idx, raw=raw, clean="", brace_before=b_before, brace_after=brace_depth,
                    paren_before=p_before, paren_after=paren_depth, indent=indent,
                    is_blank=True, is_comment=False, is_decorator=False, is_clause_header=False,
                    has_open_brace=False,
                )
            )
            continue

        clean_chars: List[str] = []
        i = 0
        n = len(raw)
        had_code_token = False
        had_comment_token = in_block_comment
        saw_open_brace = False

        while i < n:
            ch = raw[i]
            nxt = raw[i + 1] if i + 1 < n else ""
            nxt2 = raw[i : i + 3]

            if in_block_comment:
                had_comment_token = True
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                else:
                    i += 1
                continue

            if in_string is not None:
                if ch == "\\":
                    i += 2
                    continue
                if len(in_string) == 3 and nxt2 == in_string:
                    in_string = None
                    clean_chars.append('"')
                    i += 3
                    continue
                if len(in_string) == 1 and ch == in_string:
                    in_string = None
                    clean_chars.append('"')
                    i += 1
                    continue
                i += 1
                continue

            if block_comments and ch == "/" and nxt == "*":
                had_comment_token = True
                in_block_comment = True
                i += 2
                continue
            if slash_comments and ch == "/" and nxt == "/":
                had_comment_token = True
                break
            if dash_comments and ch == "-" and nxt == "-":
                had_comment_token = True
                break
            if hash_comments and ch == "#":
                if language == "php" and nxt == "[":
                    pass
                else:
                    had_comment_token = True
                    break

            if nxt2 in ('"""', "'''") and language in {"python", "kotlin", "scala", "swift", "dart"}:
                in_string = nxt2
                had_code_token = True
                clean_chars.append('"')
                i += 3
                continue
            if ch in ('"', "'", "`"):
                if language == "rust" and ch == "'" and i + 1 < n and (raw[i + 1].isalpha() or raw[i + 1] == "_"):
                    if i + 2 >= n or raw[i + 2] != "'":
                        had_code_token = True
                        clean_chars.append(ch)
                        i += 1
                        continue
                in_string = ch
                had_code_token = True
                clean_chars.append('"')
                i += 1
                continue

            if not ch.isspace():
                had_code_token = True
            if ch == "{":
                brace_depth += 1
                saw_open_brace = True
            elif ch == "}":
                brace_depth = max(0, brace_depth - 1)
            elif ch == "(":
                paren_depth += 1
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)

            clean_chars.append(ch)
            i += 1

        clean_str = "".join(clean_chars).strip()
        is_comment = (not had_code_token) and had_comment_token
        is_decorator = _is_decorator_line(clean_str, language)
        is_clause_header = bool(_CLAUSE_HEADER_RE.match(clean_str))

        scanned.append(
            ScannedLine(
                lineno=idx,
                raw=raw,
                clean=clean_str,
                brace_before=b_before,
                brace_after=brace_depth,
                paren_before=p_before,
                paren_after=paren_depth,
                indent=indent,
                is_blank=False,
                is_comment=is_comment,
                is_decorator=is_decorator,
                is_clause_header=is_clause_header,
                has_open_brace=saw_open_brace,
            )
        )

    return scanned


def _is_decorator_line(clean: str, language: str) -> bool:
    if not clean:
        return False
    if language in {"python", "typescript", "javascript", "java", "kotlin", "scala", "swift", "dart"}:
        return clean.startswith("@") and not clean.startswith("@interface")
    if language in {"rust", "php"}:
        return clean.startswith("#[") or clean.startswith("#![")
    if language == "csharp":
        return clean.startswith("[") and clean.endswith("]")
    return False


_TS_IMPORT_FROM_RE = re.compile(r"^\s*import\s+(?:type\s+)?(.+?)\s+from\s+['\"]([^'\"]+)['\"]")
_TS_IMPORT_SIDE_RE = re.compile(r"^\s*import\s+['\"]([^'\"]+)['\"]")
_TS_REQUIRE_RE = re.compile(
    r"^\s*(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*require\(\s*['\"]([^'\"]+)['\"]\s*\)"
)
_GO_SINGLE_IMPORT_RE = re.compile(r"^\s*import\s+(?:([A-Za-z_.][A-Za-z0-9_]*)\s+)?\"([^\"]+)\"")
_GO_BLOCK_SPEC_RE = re.compile(r"^\s*(?:([A-Za-z_.][A-Za-z0-9_]*)\s+)?\"([^\"]+)\"")
_RUST_USE_RE = re.compile(r"^\s*(?:pub\s+)?use\s+([^;]+);")
_JVM_IMPORT_RE = re.compile(r"^\s*import\s+(?:static\s+)?([A-Za-z0-9_.*]+)(?:\s+as\s+([A-Za-z0-9_]+))?\s*;?")
_C_INCLUDE_RE = re.compile(r"^\s*#\s*include\s*[<\"]([^>\"]+)[>\"]")
_CS_USING_RE = re.compile(r"^\s*using\s+(?:static\s+)?(?:([A-Za-z_][A-Za-z0-9_]*)\s*=\s*)?([A-Za-z0-9_.]+)\s*;")
_RUBY_REQUIRE_RE = re.compile(r"^\s*(require|require_relative|include|extend)\s*\(?['\"]?([A-Za-z0-9_./:-]+)['\"]?\)?")
_PHP_USE_RE = re.compile(r"^\s*use\s+([A-Za-z0-9_\\]+)(?:\s+as\s+([A-Za-z0-9_]+))?\s*;")


def extract_polyglot_imports(lines: List[str], scanned: List[ScannedLine], language: str) -> List[ImportInfo]:
    """Extract structured ImportInfo records across supported languages."""
    imports: List[ImportInfo] = []
    in_go_import_block = False

    for sl in scanned:
        if sl.is_blank or sl.is_comment:
            continue
        raw = sl.raw.strip()
        ln = sl.lineno

        if language in {"typescript", "javascript"}:
            m = _TS_IMPORT_FROM_RE.match(raw)
            if m:
                spec, mod = m.group(1).strip(), m.group(2).strip()
                level = len(mod) - len(mod.lstrip(".")) if mod.startswith(".") else 0
                if spec.startswith("*"):
                    as_m = re.search(r"\*\s+as\s+([A-Za-z_$][A-Za-z0-9_$]*)", spec)
                    bound = as_m.group(1) if as_m else None
                    imports.append(ImportInfo(mod, "*", bound, level, True, ln, ln, None, sl.brace_before > 0, bound))
                else:
                    brace_part = ""
                    default_part = spec
                    if "{" in spec and "}" in spec:
                        b_start, b_end = spec.index("{"), spec.rindex("}")
                        brace_part = spec[b_start + 1 : b_end]
                        default_part = spec[:b_start].strip().rstrip(",").strip()
                    if default_part:
                        imports.append(ImportInfo(mod, "default", default_part, level, True, ln, ln, None, sl.brace_before > 0, default_part))
                    if brace_part:
                        for item in brace_part.split(","):
                            item = item.strip()
                            if not item:
                                continue
                            if item.startswith("type "):
                                item = item[5:].strip()
                            if " as " in item:
                                orig, alias = [p.strip() for p in item.split(" as ", 1)]
                                imports.append(ImportInfo(mod, orig, alias, level, True, ln, ln, None, sl.brace_before > 0, alias))
                            else:
                                imports.append(ImportInfo(mod, item, None, level, True, ln, ln, None, sl.brace_before > 0, item))
                continue
            m = _TS_IMPORT_SIDE_RE.match(raw)
            if m:
                mod = m.group(1)
                imports.append(ImportInfo(mod, None, None, 0, False, ln, ln, None, sl.brace_before > 0, None))
                continue
            m = _TS_REQUIRE_RE.match(raw)
            if m:
                bound, mod = m.group(1), m.group(2)
                imports.append(ImportInfo(mod, None, bound, 0, False, ln, ln, None, sl.brace_before > 0, bound))
                continue

        elif language == "go":
            if re.match(r"^\s*import\s*\(\s*$", raw):
                in_go_import_block = True
                continue
            if in_go_import_block:
                if raw.startswith(")"):
                    in_go_import_block = False
                    continue
                m = _GO_BLOCK_SPEC_RE.match(raw)
                if m:
                    alias, pkg = m.group(1), m.group(2)
                    bound = None if alias in (".", "_") else (alias or pkg.split("/")[-1])
                    imports.append(ImportInfo(pkg, None, alias, 0, False, ln, ln, None, False, bound))
                continue
            m = _GO_SINGLE_IMPORT_RE.match(raw)
            if m:
                alias, pkg = m.group(1), m.group(2)
                bound = None if alias in (".", "_") else (alias or pkg.split("/")[-1])
                imports.append(ImportInfo(pkg, None, alias, 0, False, ln, ln, None, False, bound))

        elif language == "rust":
            m = _RUST_USE_RE.match(raw)
            if m:
                spec = m.group(1).strip()
                if "{" in spec and "}" in spec:
                    prefix = spec[: spec.index("{")].rstrip(":")
                    inner = spec[spec.index("{") + 1 : spec.rindex("}")]
                    for part in inner.split(","):
                        part = part.strip()
                        if not part or part == "self":
                            continue
                        if " as " in part:
                            nm, alias = [x.strip() for x in part.split(" as ", 1)]
                            imports.append(ImportInfo(prefix, nm, alias, 0, True, ln, ln, None, sl.brace_before > 0, alias))
                        else:
                            bound = part.split("::")[-1]
                            imports.append(ImportInfo(prefix, part, None, 0, True, ln, ln, None, sl.brace_before > 0, bound))
                elif " as " in spec:
                    path, alias = [x.strip() for x in spec.split(" as ", 1)]
                    imports.append(ImportInfo(path, None, alias, 0, False, ln, ln, None, sl.brace_before > 0, alias))
                else:
                    bound = None if spec.endswith("::*") else spec.split("::")[-1]
                    imports.append(ImportInfo(spec, "*" if bound is None else None, None, 0, False, ln, ln, None, sl.brace_before > 0, bound))

        elif language in {"java", "kotlin", "scala", "dart", "swift"}:
            m = _JVM_IMPORT_RE.match(raw)
            if m:
                path, alias = m.group(1), m.group(2)
                is_wild = path.endswith(".*") or path.endswith("._")
                bound = None if is_wild else (alias or path.split(".")[-1])
                imports.append(ImportInfo(path, "*" if is_wild else None, alias, 0, False, ln, ln, None, False, bound))

        elif language in {"c", "cpp"}:
            m = _C_INCLUDE_RE.match(raw)
            if m:
                hdr = m.group(1)
                stem = os.path.splitext(os.path.basename(hdr))[0]
                imports.append(ImportInfo(hdr, None, None, 0, False, ln, ln, None, False, stem))

        elif language == "csharp":
            m = _CS_USING_RE.match(raw)
            if m:
                alias, ns = m.group(1), m.group(2)
                bound = alias or ns.split(".")[-1]
                imports.append(ImportInfo(ns, None, alias, 0, False, ln, ln, None, False, bound))

        elif language == "ruby":
            m = _RUBY_REQUIRE_RE.match(raw)
            if m:
                kind_kw, target = m.group(1), m.group(2)
                bound = target.split("/")[-1].split("::")[-1]
                imports.append(ImportInfo(target, None, None, 1 if kind_kw == "require_relative" else 0, False, ln, ln, None, False, bound))

        elif language == "php":
            m = _PHP_USE_RE.match(raw)
            if m:
                path, alias = m.group(1), m.group(2)
                bound = alias or path.split("\\")[-1]
                imports.append(ImportInfo(path, None, alias, 0, False, ln, ln, None, False, bound))

    return imports


@dataclass
class _MatchedDecl:
    kind: EntityKind
    name: str
    is_async: bool
    bases: List[str]
    receiver: Optional[str] = None


_CLASS_LIKE_RE = re.compile(
    r"^(?:(?:export|default|public|private|protected|internal|abstract|final|sealed|static|open|data|value|inline|partial|unsafe|pub(?:\([^)]*\))?)\s+)*"
    r"(class|struct|interface|trait|enum|record|object|protocol|contract|namespace|module)\s+"
    r"([A-Za-z_][A-Za-z0-9_]*)"
    r"(?:\s*<[^>]*>)?"
    r"(.*)$"
)

_RUST_IMPL_RE = re.compile(
    r"^(?:unsafe\s+)?impl(?:\s*<[^>]*>)?\s+"
    r"(?:([A-Za-z_][A-Za-z0-9_:<>]*)\s+for\s+)?"
    r"([A-Za-z_][A-Za-z0-9_:<>&']*)"
)

_GO_TYPE_RE = re.compile(r"^type\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s+(struct|interface)\b")
_GO_TYPE_ALIAS_RE = re.compile(r"^type\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[[^\]]*\])?\s+([A-Za-z0-9_.*\[\]]+)")
_TS_TYPE_ALIAS_RE = re.compile(r"^(?:export\s+)?(?:declare\s+)?type\s+([A-Za-z_$][A-Za-z0-9_$]*)(?:\s*<[^>]*>)?\s*=")

_GO_FUNC_RE = re.compile(
    r"^func\s+(?:\(\s*(?:[A-Za-z_][A-Za-z0-9_]*\s+)?\*?([A-Za-z_][A-Za-z0-9_]*)(?:\[[^\]]*\])?\s*\)\s*)?"
    r"([A-Za-z_][A-Za-z0-9_]*)\s*(?:\[[^\]]*\])?\s*\("
)

_RUST_FN_RE = re.compile(
    r"^(?:pub(?:\([^)]*\))?\s+)?(?:const\s+)?(?:async\s+)?(?:unsafe\s+)?(?:extern\s+(?:\"[^\"]*\"\s+)?)?"
    r"fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*(?:<[^>]*>)?\s*\("
)

_KEYWORD_FUNC_RE = re.compile(
    r"^(?:(?:export|default|public|private|protected|internal|static|final|override|open|inline|suspend|async|virtual|extern|fun|function|func|def)\s+)*"
    r"(?:fun|function|func|def)\s+(?:\*\s*)?"
    r"(?:([A-Za-z_][A-Za-z0-9_]*)\.)?([A-Za-z_$][A-Za-z0-9_$]*)\s*(?:<[^>]*>)?\s*\("
)

_TS_ARROW_FUNC_RE = re.compile(
    r"^(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*(?::\s*[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*(?::\s*[^=]+)?=>"
)

_TYPED_METHOD_OR_FUNC_RE = re.compile(
    r"^(?:(?:export|public|private|protected|internal|static|final|abstract|virtual|override|async|inline|constexpr|explicit|friend|synchronized|native|get|set|readonly)\s+)*"
    r"(?:template\s*<[^>]+>\s*)?"
    r"(?:[A-Za-z_~][A-Za-z0-9_:<>,.*&\s\[\]?]*?\s+)?"
    r"([A-Za-z_~][A-Za-z0-9_]*(?:::[A-Za-z_~][A-Za-z0-9_]*)?)\s*\("
)

_SHELL_FUNC_RE = re.compile(
    r"^(?:function\s+([A-Za-z_][A-Za-z0-9_-]*)(?:\s*\(\s*\))?|([A-Za-z_][A-Za-z0-9_-]*)\s*\(\s*\))\s*\{?"
)

_RUBY_MODULE_OR_CLASS_RE = re.compile(
    r"^(module|class)\s+([A-Za-z_][A-Za-z0-9_:]*)(?:\s*<\s*([A-Za-z_][A-Za-z0-9_:]*))?"
)
_RUBY_DEF_RE = re.compile(r"^def\s+(?:(self)\.)?([A-Za-z_][A-Za-z0-9_?!=\[\]]*)")
_ELIXIR_MOD_RE = re.compile(r"^defmodule\s+([A-Za-z0-9_.]+)\s+do\b")
_ELIXIR_DEF_RE = re.compile(r"^(def|defp|defmacro)\s+([A-Za-z_][A-Za-z0-9_?!]*)")

_SQL_CREATE_RE = re.compile(
    r"^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(?:TEMP(?:ORARY)?\s+|UNIQUE\s+|MATERIALIZED\s+)*"
    r"(TABLE|VIEW|FUNCTION|PROCEDURE|TRIGGER|INDEX|TYPE)\s+"
    r"(?:IF\s+NOT\s+EXISTS\s+)?"
    r"([A-Za-z0-9_.\"`\[\]]+)",
    re.IGNORECASE,
)


def _extract_bases(tail: str, language: str) -> List[str]:
    tail = tail.split("{")[0].strip()
    if not tail:
        return []
    bases: List[str] = []
    for kw in ("extends", "implements", "with"):
        m = re.search(rf"\b{kw}\s+([A-Za-z0-9_.,\s<>]+?)(?=\b(?:extends|implements|with|where)\b|$)", tail)
        if m:
            for item in m.group(1).split(","):
                cleaned = re.sub(r"<[^>]*>", "", item).strip()
                if cleaned and re.match(r"^[A-Za-z_][A-Za-z0-9_.:]*$", cleaned):
                    bases.append(cleaned)
    if not bases and ":" in tail:
        after_colon = tail.split(":", 1)[1].split("where")[0]
        for item in after_colon.split(","):
            item = re.sub(r"\b(public|private|protected|virtual)\b", "", item)
            cleaned = re.sub(r"<[^>]*>", "", item).strip().split("(")[0].strip()
            if cleaned and re.match(r"^[A-Za-z_][A-Za-z0-9_.:]*$", cleaned):
                bases.append(cleaned)
    return bases


def _match_brace_declaration(
    clean: str, language: str, owner: Optional[Entity]
) -> Optional[_MatchedDecl]:
    if not clean or clean.startswith(("//", "#", "/*", "*", "}", ";")):
        return None

    if language == "go":
        m = _GO_TYPE_RE.match(clean)
        if m:
            name, kind_str = m.group(1), m.group(2)
            kind = EntityKind.STRUCT if kind_str == "struct" else EntityKind.INTERFACE
            return _MatchedDecl(kind=kind, name=name, is_async=False, bases=[])
        m = _GO_FUNC_RE.match(clean)
        if m:
            recv, name = m.group(1), m.group(2)
            kind = EntityKind.METHOD if recv else EntityKind.FUNCTION
            return _MatchedDecl(kind=kind, name=name, is_async=False, bases=[], receiver=recv)
        m = _GO_TYPE_ALIAS_RE.match(clean)
        if m and "{" not in clean:
            return _MatchedDecl(kind=EntityKind.TYPE_ALIAS, name=m.group(1), is_async=False, bases=[m.group(2)])
        return None

    if language == "rust":
        m = _RUST_IMPL_RE.match(clean)
        if m:
            trait_name, self_type = m.group(1), m.group(2)
            clean_type = re.sub(r"<[^>]*>", "", self_type).strip()
            bases = [re.sub(r"<[^>]*>", "", trait_name).strip()] if trait_name else []
            return _MatchedDecl(kind=EntityKind.IMPL, name=clean_type, is_async=False, bases=bases)
        m = _RUST_FN_RE.match(clean)
        if m:
            name = m.group(1)
            is_async = bool(re.search(r"\basync\s+fn\b", clean))
            kind = EntityKind.METHOD if (owner and owner.kind in _CONTAINER_KINDS) else EntityKind.FUNCTION
            return _MatchedDecl(kind=kind, name=name, is_async=is_async, bases=[])

    if language == "shell":
        m = _SHELL_FUNC_RE.match(clean)
        if m:
            name = m.group(1) or m.group(2)
            if name not in _NON_CALL_KEYWORDS:
                return _MatchedDecl(kind=EntityKind.FUNCTION, name=name, is_async=False, bases=[])
        return None

    if language == "typescript":
        m = _TS_TYPE_ALIAS_RE.match(clean)
        if m:
            return _MatchedDecl(kind=EntityKind.TYPE_ALIAS, name=m.group(1), is_async=False, bases=[])

    m = _CLASS_LIKE_RE.match(clean)
    if m:
        kw, name, tail = m.group(1), m.group(2), m.group(3)
        kind_map = {
            "class": EntityKind.CLASS,
            "record": EntityKind.CLASS,
            "object": EntityKind.CLASS,
            "contract": EntityKind.CLASS,
            "struct": EntityKind.STRUCT,
            "interface": EntityKind.INTERFACE,
            "protocol": EntityKind.INTERFACE,
            "trait": EntityKind.TRAIT,
            "enum": EntityKind.ENUM,
            "namespace": EntityKind.NAMESPACE,
            "module": EntityKind.NAMESPACE,
        }
        return _MatchedDecl(
            kind=kind_map.get(kw, EntityKind.CLASS),
            name=name,
            is_async=False,
            bases=_extract_bases(tail, language),
        )

    if language in {"typescript", "javascript"}:
        m = _TS_ARROW_FUNC_RE.match(clean)
        if m:
            name = m.group(1)
            is_async = "async " in clean
            kind = EntityKind.METHOD if (owner and owner.kind in _CONTAINER_KINDS) else EntityKind.FUNCTION
            return _MatchedDecl(kind=kind, name=name, is_async=is_async, bases=[])

    m = _KEYWORD_FUNC_RE.match(clean)
    if m:
        recv, name = m.group(1), m.group(2)
        if name not in _NON_CALL_KEYWORDS:
            is_async = bool(re.search(r"\b(async|suspend)\b", clean))
            kind = EntityKind.METHOD if (recv or (owner and owner.kind in _CONTAINER_KINDS)) else EntityKind.FUNCTION
            return _MatchedDecl(kind=kind, name=name, is_async=is_async, bases=[], receiver=recv)

    first_word = clean.split("(")[0].split()[0] if clean.split("(")[0].split() else ""
    if first_word in _NON_CALL_KEYWORDS or "=" in clean.split("(")[0]:
        return None
    if clean.startswith(("return ", "throw ", "new ", "case ", "delete ", "import ", "export default ")):
        return None

    if owner is not None and owner.kind not in _CONTAINER_KINDS:
        return None
    m = _TYPED_METHOD_OR_FUNC_RE.match(clean)
    if m:
        raw_name = m.group(1)
        if raw_name in _NON_CALL_KEYWORDS:
            return None
        recv = None
        name = raw_name
        if "::" in raw_name:
            recv, name = raw_name.rsplit("::", 1)
        if language in {"typescript", "javascript"} and owner is None:
            return None
        is_async = bool(re.search(r"\basync\b", clean))
        if owner and owner.kind in _CONTAINER_KINDS:
            kind = EntityKind.CONSTRUCTOR if (name == owner.name or name == "constructor" or name == "__construct") else EntityKind.METHOD
        elif recv:
            kind = EntityKind.METHOD
        else:
            kind = EntityKind.FUNCTION
        return _MatchedDecl(kind=kind, name=name, is_async=is_async, bases=[], receiver=recv)

    return None


def _find_signature_and_block_end(
    scanned: List[ScannedLine], decl_idx: int, language: str
) -> Optional[Tuple[int, int, str]]:
    n = len(scanned)
    start_sl = scanned[decl_idx]
    base_brace = start_sl.brace_before

    sig_end_idx = decl_idx
    opened_block = False
    while sig_end_idx < n:
        sl = scanned[sig_end_idx]
        if sl.brace_after > base_brace or sl.has_open_brace:
            opened_block = True
            break
        if sl.paren_after <= start_sl.paren_before and ";" in sl.clean:
            sig_text = _normalize_sig(scanned, decl_idx, sig_end_idx)
            return sl.lineno, sl.lineno, sig_text
        if (
            language == "typescript"
            and sl.paren_after <= start_sl.paren_before
            and sig_end_idx > decl_idx
            and sl.clean.endswith(";")
        ):
            sig_text = _normalize_sig(scanned, decl_idx, sig_end_idx)
            return sl.lineno, sl.lineno, sig_text
        if sig_end_idx - decl_idx > 25:
            return None
        if sig_end_idx > decl_idx and sl.brace_after < base_brace:
            return None
        if (
            sig_end_idx == decl_idx
            and sl.paren_after == start_sl.paren_before
            and clean_starts_type_alias(sl.clean, language)
            and not sl.clean.endswith(("=", "|", "&", "{", "("))
        ):
            sig_text = _normalize_sig(scanned, decl_idx, sig_end_idx)
            return sl.lineno, sl.lineno, sig_text
        if sl.paren_after <= start_sl.paren_before and "{" not in sl.clean:
            nxt_idx = sig_end_idx + 1
            while nxt_idx < n and (scanned[nxt_idx].is_blank or scanned[nxt_idx].is_comment):
                nxt_idx += 1
            if nxt_idx < n and scanned[nxt_idx].clean.startswith("{"):
                sig_end_idx = nxt_idx
                opened_block = True
                break
            if sig_end_idx > decl_idx:
                return None
        sig_end_idx += 1

    if not opened_block or sig_end_idx >= n:
        return None

    sig_text = _normalize_sig(scanned, decl_idx, sig_end_idx)
    header_end_line = scanned[sig_end_idx].lineno

    end_idx = sig_end_idx
    while end_idx < n:
        if scanned[end_idx].brace_after <= base_brace:
            return header_end_line, scanned[end_idx].lineno, sig_text
        end_idx += 1

    return header_end_line, scanned[-1].lineno, sig_text


def clean_starts_type_alias(clean: str, language: str) -> bool:
    if language == "go" and _GO_TYPE_ALIAS_RE.match(clean):
        return True
    if language == "typescript" and _TS_TYPE_ALIAS_RE.match(clean):
        return True
    return False


def _normalize_sig(scanned: List[ScannedLine], start_idx: int, end_idx: int) -> str:
    parts: List[str] = []
    for i in range(start_idx, end_idx + 1):
        c = scanned[i].clean
        if not c:
            continue
        if "{" in c:
            c = c[: c.index("{")].strip()
        if c.endswith(";"):
            c = c[:-1].strip()
        if c:
            parts.append(c)
    joined = " ".join(parts)
    return re.sub(r"\s+", " ", joined).strip()


def _collect_leading_decorators_and_docs(
    scanned: List[ScannedLine], decl_idx: int, floor_line: int
) -> Tuple[int, List[str], Optional[str], Optional[Tuple[int, int]]]:
    start_line = scanned[decl_idx].lineno
    decorators: List[str] = []
    doc_lines: List[str] = []
    doc_start: Optional[int] = None
    doc_end: Optional[int] = None

    idx = decl_idx - 1
    while idx >= 0 and scanned[idx].lineno > floor_line:
        sl = scanned[idx]
        if sl.is_decorator:
            decorators.append(sl.clean.lstrip("@").strip())
            start_line = sl.lineno
            idx -= 1
            continue
        if sl.is_comment:
            raw_c = sl.raw.strip()
            cleaned_c = re.sub(r"^(?:///|//!|/\*\*?|\*/|\*|//|#|--)\s?", "", raw_c).rstrip("*/").strip()
            if cleaned_c:
                doc_lines.append(cleaned_c)
            if doc_end is None:
                doc_end = sl.lineno
            doc_start = sl.lineno
            idx -= 1
            continue
        break

    decorators.reverse()
    doc_lines.reverse()
    docstring = "\n".join(doc_lines).strip() if doc_lines else None
    doc_range = (doc_start, doc_end) if (docstring and doc_start and doc_end) else None
    return start_line, decorators, docstring, doc_range


def _extract_calls_in_range(
    scanned: List[ScannedLine], start_line: int, end_line: int, own_name: str, language: str = ""
) -> List[str]:
    seen: Set[str] = set()
    calls: List[str] = []
    for i in range(start_line - 1, min(end_line, len(scanned))):
        clean = scanned[i].clean
        if not clean:
            continue
        if language == "shell" and i > start_line - 1:
            m_sh = _SHELL_CMD_RE.match(clean)
            if m_sh:
                cmd = m_sh.group(1)
                if cmd not in _SHELL_BUILTINS and cmd != own_name and cmd not in seen:
                    seen.add(cmd)
                    calls.append(cmd)
        for m in _CALL_RE.finditer(clean):
            target = m.group(1)
            short = target.split(".")[-1].split("::")[-1]
            if short in _NON_CALL_KEYWORDS or target in _NON_CALL_KEYWORDS:
                continue
            if i == start_line - 1 and short == own_name:
                continue
            if target not in seen:
                seen.add(target)
                calls.append(target)
    return calls


def parse_polyglot_source(
    source: str, file_path: str, module_name: str, language: str
) -> ParsedModule:
    """Parse non-Python source files into a `ParsedModule` for syntax-aware chunking & Graph RAG."""
    lines = split_lines(source)
    info = ModuleInfo(
        id=f"{file_path}::<module>",
        file_path=file_path,
        module_name=module_name,
        line_count=len(lines),
        content_hash=hashlib.sha256(source.encode("utf-8", "surrogatepass")).hexdigest(),
        language=language,
    )
    if not lines:
        return ParsedModule(info, [], lines, [], [], {})

    scanned = scan_source_lines(lines, language)
    info.imports = extract_polyglot_imports(lines, scanned, language)

    if scanned and scanned[0].is_comment:
        m_doc_lines: List[str] = []
        end_doc = 1
        for sl in scanned:
            if sl.is_comment:
                c = re.sub(r"^(?:///|//!|/\*\*?|\*/|\*|//|#|--)\s?", "", sl.raw.strip()).rstrip("*/").strip()
                if c:
                    m_doc_lines.append(c)
                end_doc = sl.lineno
            else:
                break
        if m_doc_lines:
            info.docstring = "\n".join(m_doc_lines)
            info.docstring_range = (1, end_doc)

    name_lines: Dict[str, List[int]] = defaultdict(list)
    for sl in scanned:
        if sl.clean:
            for ident in set(_IDENT_RE.findall(sl.clean)):
                name_lines[ident].append(sl.lineno)

    entities: List[Entity] = []
    occurrences: Dict[str, int] = defaultdict(int)
    stmt_starts: Dict[int, int] = {}
    protected_headers: List[int] = [sl.lineno for sl in scanned if sl.is_clause_header]

    if language in {"ruby", "elixir", "lua"}:
        module_body = _parse_keyword_block_scope(
            scanned, file_path, module_name, info.id, language, entities, occurrences, stmt_starts
        )
    elif language == "sql":
        module_body = _parse_sql_scope(
            scanned, file_path, module_name, info.id, language, entities, occurrences, stmt_starts
        )
    else:
        module_body = _parse_brace_scope(
            scanned=scanned,
            lo_idx=0,
            hi_idx=len(scanned) - 1,
            owner=None,
            depth=0,
            file_path=file_path,
            module_name=module_name,
            module_id=info.id,
            language=language,
            entities=entities,
            occurrences=occurrences,
            stmt_starts=stmt_starts,
        )

    entities.sort(key=lambda e: (e.start_line, -e.end_line))
    info.entity_ids = [e.id for e in entities]

    return ParsedModule(
        info=info,
        entities=entities,
        lines=lines,
        module_body=module_body,
        stmt_starts=sorted(stmt_starts.items()),
        name_lines=dict(name_lines),
        protected_headers=protected_headers,
    )


def _parse_brace_scope(
    scanned: List[ScannedLine],
    lo_idx: int,
    hi_idx: int,
    owner: Optional[Entity],
    depth: int,
    file_path: str,
    module_name: str,
    module_id: str,
    language: str,
    entities: List[Entity],
    occurrences: Dict[str, int],
    stmt_starts: Dict[int, int],
) -> List[StmtSpan]:
    spans: List[StmtSpan] = []
    idx = lo_idx
    prev_end_line = scanned[lo_idx].lineno - 1 if lo_idx < len(scanned) else 0
    scope_brace = scanned[lo_idx].brace_before if lo_idx <= hi_idx and lo_idx < len(scanned) else 0

    while idx <= hi_idx:
        sl = scanned[idx]
        if sl.is_blank or sl.is_comment or sl.is_decorator:
            idx += 1
            continue

        rel_depth = max(0, sl.brace_before - scope_brace) + depth
        if not sl.is_clause_header and sl.paren_before == 0 and sl.clean not in {"{", "}", "};"}:
            prev_d = stmt_starts.get(sl.lineno)
            stmt_starts[sl.lineno] = rel_depth if prev_d is None else min(prev_d, rel_depth)

        if sl.brace_before == scope_brace and sl.paren_before == 0:
            matched = _match_brace_declaration(sl.clean, language, owner)
            if matched is not None:
                bounds = _find_signature_and_block_end(scanned, idx, language)
                if bounds is not None:
                    hdr_end_line, end_line, sig = bounds
                    start_line, decorators, doc, doc_range = _collect_leading_decorators_and_docs(
                        scanned, idx, prev_end_line
                    )
                    ent = _create_entity(
                        matched=matched,
                        owner=owner,
                        file_path=file_path,
                        module_name=module_name,
                        module_id=module_id,
                        language=language,
                        start_line=start_line,
                        def_line=sl.lineno,
                        hdr_end_line=hdr_end_line,
                        end_line=end_line,
                        signature=sig,
                        decorators=decorators,
                        docstring=doc,
                        doc_range=doc_range,
                        scanned=scanned,
                        occurrences=occurrences,
                    )
                    entities.append(ent)
                    spans.append(StmtSpan(start_line, end_line, ent.id))

                    if end_line > hdr_end_line:
                        inner_lo = hdr_end_line
                        inner_hi = end_line - 2
                        if inner_lo <= inner_hi:
                            ent.body = _parse_brace_scope(
                                scanned=scanned,
                                lo_idx=inner_lo,
                                hi_idx=inner_hi,
                                owner=ent,
                                depth=depth + 1,
                                file_path=file_path,
                                module_name=module_name,
                                module_id=module_id,
                                language=language,
                                entities=entities,
                                occurrences=occurrences,
                                stmt_starts=stmt_starts,
                            )

                    prev_end_line = end_line
                    idx = end_line
                    continue

        if sl.brace_after > sl.brace_before:
            target_b = sl.brace_before
            end_i = idx
            while end_i < hi_idx and scanned[end_i].brace_after > target_b:
                end_i += 1
                if not scanned[end_i].is_blank and not scanned[end_i].is_comment and not scanned[end_i].is_clause_header:
                    d = max(0, scanned[end_i].brace_before - scope_brace) + depth
                    stmt_starts.setdefault(scanned[end_i].lineno, d)
            end_line = scanned[end_i].lineno
            spans.append(StmtSpan(sl.lineno, end_line, None))
            prev_end_line = end_line
            idx = end_i + 1
        else:
            spans.append(StmtSpan(sl.lineno, sl.lineno, None))
            prev_end_line = sl.lineno
            idx += 1

    return spans


def _create_entity(
    matched: _MatchedDecl,
    owner: Optional[Entity],
    file_path: str,
    module_name: str,
    module_id: str,
    language: str,
    start_line: int,
    def_line: int,
    hdr_end_line: int,
    end_line: int,
    signature: str,
    decorators: List[str],
    docstring: Optional[str],
    doc_range: Optional[Tuple[int, int]],
    scanned: List[ScannedLine],
    occurrences: Dict[str, int],
) -> Entity:
    if owner is not None:
        local = f"{owner.local_qualname}.{matched.name}"
        enc_class = owner.qualified_name if owner.kind in _CONTAINER_KINDS else owner.enclosing_class
        enc_func = owner.qualified_name if owner.kind not in _CONTAINER_KINDS else owner.enclosing_function
        parent_id = owner.id
    elif matched.receiver:
        local = f"{matched.receiver}.{matched.name}"
        enc_class = f"{module_name}.{matched.receiver}" if module_name else matched.receiver
        enc_func = None
        parent_id = module_id
    else:
        local = matched.name
        enc_class = None
        enc_func = None
        parent_id = module_id

    occurrences[local] += 1
    n = occurrences[local]
    eid = f"{file_path}::{local}" + (f"#{n}" if n > 1 else "")
    qualified = f"{module_name}.{local}" if module_name else local
    calls = [] if matched.kind in _CONTAINER_KINDS else _extract_calls_in_range(scanned, def_line, end_line, matched.name, language=language)

    return Entity(
        id=eid,
        kind=matched.kind,
        name=matched.name,
        local_qualname=local,
        qualified_name=qualified,
        file_path=file_path,
        start_line=start_line,
        end_line=end_line,
        def_line=def_line,
        header_end_line=hdr_end_line,
        signature=signature,
        decorators=decorators,
        is_async=matched.is_async,
        docstring=docstring,
        docstring_range=doc_range,
        parent_entity_id=parent_id,
        enclosing_class=enc_class,
        enclosing_function=enc_func,
        direct=True,
        language=language,
        bases=matched.bases,
        calls=calls,
    )


_END_BLOCK_OPENERS_RE = re.compile(
    r"(?:^\s*(?:class|module|def|defp|defmodule|defmacro|if|unless|case|begin|for|while|until|function|local\s+function)\b|\bdo\b(?:\s*\|[^|]*\|)?\s*$)"
)
_END_TOKEN_RE = re.compile(r"\bend\b")


def _parse_keyword_block_scope(
    scanned: List[ScannedLine],
    file_path: str,
    module_name: str,
    module_id: str,
    language: str,
    entities: List[Entity],
    occurrences: Dict[str, int],
    stmt_starts: Dict[int, int],
) -> List[StmtSpan]:
    spans: List[StmtSpan] = []
    n = len(scanned)

    def _walk(lo: int, hi: int, owner: Optional[Entity], depth: int) -> List[StmtSpan]:
        local_spans: List[StmtSpan] = []
        idx = lo
        prev_end = scanned[lo].lineno - 1 if lo < n else 0
        while idx <= hi:
            sl = scanned[idx]
            if sl.is_blank or sl.is_comment:
                idx += 1
                continue
            if not sl.is_clause_header:
                stmt_starts.setdefault(sl.lineno, depth)

            matched: Optional[_MatchedDecl] = None
            if language == "ruby":
                m_cls = _RUBY_MODULE_OR_CLASS_RE.match(sl.clean)
                if m_cls:
                    kw, nm, base = m_cls.group(1), m_cls.group(2), m_cls.group(3)
                    matched = _MatchedDecl(
                        kind=EntityKind.NAMESPACE if kw == "module" else EntityKind.CLASS,
                        name=nm,
                        is_async=False,
                        bases=[base] if base else [],
                    )
                else:
                    m_def = _RUBY_DEF_RE.match(sl.clean)
                    if m_def:
                        is_self, nm = m_def.group(1), m_def.group(2)
                        kind = EntityKind.METHOD if (owner or is_self) else EntityKind.FUNCTION
                        matched = _MatchedDecl(kind=kind, name=nm, is_async=False, bases=[])
            elif language == "elixir":
                m_mod = _ELIXIR_MOD_RE.match(sl.clean)
                if m_mod:
                    matched = _MatchedDecl(kind=EntityKind.NAMESPACE, name=m_mod.group(1), is_async=False, bases=[])
                else:
                    m_def = _ELIXIR_DEF_RE.match(sl.clean)
                    if m_def and ", do:" not in sl.clean:
                        matched = _MatchedDecl(
                            kind=EntityKind.METHOD if owner else EntityKind.FUNCTION,
                            name=m_def.group(2),
                            is_async=False,
                            bases=[],
                        )
            elif language == "lua":
                m_fn = re.match(
                    r"^(?:local\s+)?function\s+(?:([A-Za-z_][A-Za-z0-9_]*)[.:])?([A-Za-z_][A-Za-z0-9_]*)\s*\(",
                    sl.clean,
                )
                if m_fn:
                    recv, nm = m_fn.group(1), m_fn.group(2)
                    matched = _MatchedDecl(
                        kind=EntityKind.METHOD if recv else EntityKind.FUNCTION,
                        name=nm,
                        is_async=False,
                        bases=[],
                        receiver=recv,
                    )

            if matched is not None:
                kw_depth = 1
                end_i = idx + 1
                while end_i <= hi and kw_depth > 0:
                    c = scanned[end_i].clean
                    if c:
                        if _END_BLOCK_OPENERS_RE.search(c):
                            kw_depth += 1
                        ends = len(_END_TOKEN_RE.findall(c))
                        kw_depth -= ends
                    if kw_depth <= 0:
                        break
                    end_i += 1
                end_i = min(end_i, hi)
                end_line = scanned[end_i].lineno
                start_line, decorators, doc, doc_range = _collect_leading_decorators_and_docs(scanned, idx, prev_end)
                ent = _create_entity(
                    matched=matched,
                    owner=owner,
                    file_path=file_path,
                    module_name=module_name,
                    module_id=module_id,
                    language=language,
                    start_line=start_line,
                    def_line=sl.lineno,
                    hdr_end_line=sl.lineno,
                    end_line=end_line,
                    signature=sl.clean,
                    decorators=decorators,
                    docstring=doc,
                    doc_range=doc_range,
                    scanned=scanned,
                    occurrences=occurrences,
                )
                entities.append(ent)
                local_spans.append(StmtSpan(start_line, end_line, ent.id))
                if end_i - 1 >= idx + 1:
                    ent.body = _walk(idx + 1, end_i - 1, ent, depth + 1)
                prev_end = end_line
                idx = end_i + 1
                continue

            local_spans.append(StmtSpan(sl.lineno, sl.lineno, None))
            prev_end = sl.lineno
            idx += 1
        return local_spans

    if n > 0:
        spans = _walk(0, n - 1, None, 0)
    return spans


def _parse_sql_scope(
    scanned: List[ScannedLine],
    file_path: str,
    module_name: str,
    module_id: str,
    language: str,
    entities: List[Entity],
    occurrences: Dict[str, int],
    stmt_starts: Dict[int, int],
) -> List[StmtSpan]:
    spans: List[StmtSpan] = []
    n = len(scanned)
    idx = 0
    prev_end = 0
    while idx < n:
        sl = scanned[idx]
        if sl.is_blank or sl.is_comment:
            idx += 1
            continue
        stmt_starts.setdefault(sl.lineno, 0)
        m = _SQL_CREATE_RE.match(sl.clean)
        if m:
            obj_kind, raw_name = m.group(1).upper(), m.group(2).strip('"`[]')
            name = raw_name.split(".")[-1]
            kind = EntityKind.FUNCTION if obj_kind in {"FUNCTION", "PROCEDURE", "TRIGGER"} else EntityKind.STRUCT
            end_i = idx
            in_dollar_body = "$$" in sl.raw
            while end_i < n:
                if end_i > idx and "$$" in scanned[end_i].raw:
                    in_dollar_body = not in_dollar_body
                if not in_dollar_body and ";" in scanned[end_i].clean:
                    break
                end_i += 1
            end_i = min(end_i, n - 1)
            end_line = scanned[end_i].lineno
            start_line, decorators, doc, doc_range = _collect_leading_decorators_and_docs(scanned, idx, prev_end)
            matched = _MatchedDecl(kind=kind, name=name, is_async=False, bases=[])
            ent = _create_entity(
                matched=matched,
                owner=None,
                file_path=file_path,
                module_name=module_name,
                module_id=module_id,
                language=language,
                start_line=start_line,
                def_line=sl.lineno,
                hdr_end_line=sl.lineno,
                end_line=end_line,
                signature=sl.clean.rstrip(";").strip(),
                decorators=decorators,
                docstring=doc,
                doc_range=doc_range,
                scanned=scanned,
                occurrences=occurrences,
            )
            entities.append(ent)
            spans.append(StmtSpan(start_line, end_line, ent.id))
            prev_end = end_line
            idx = end_i + 1
            continue

        spans.append(StmtSpan(sl.lineno, sl.lineno, None))
        prev_end = sl.lineno
        idx += 1
    return spans
