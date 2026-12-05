"""Repository discovery, safe file decoding, and cross-file Graph RAG indexing.

The repository is only ever opened for reading (``"rb"``); nothing is written.
Per-file failures become ``FileIssue`` records instead of aborting the run.
"""
from __future__ import annotations

import fnmatch
import os
import tokenize
from typing import Dict, List, Optional, Tuple

from .chunker import chunk_source
from .config import ChunkerConfig, DiscoveryConfig
from .models import FileIssue, GraphEdge, RepositoryIndex
from .parser import detect_language, module_name_from_path


def _read_file_bytes(path: str) -> bytes:
    """The single place the repository is read from (patched in tests)."""
    with open(path, "rb") as fh:
        return fh.read()


def _is_excluded_dir(name: str, rel: str, abs_path: str, cfg: DiscoveryConfig) -> bool:
    if any(fnmatch.fnmatchcase(name, pat) for pat in cfg.all_exclude_dirs):
        return True
    if any(fnmatch.fnmatchcase(rel, pat) for pat in cfg.exclude_globs):
        return True
    return cfg.detect_virtualenvs and os.path.isfile(os.path.join(abs_path, "pyvenv.cfg"))


def _discover(root: str, cfg: DiscoveryConfig) -> Tuple[List[str], List[FileIssue]]:
    if not os.path.isdir(root):
        raise NotADirectoryError(f"not a directory: {root}")
    issues: List[FileIssue] = []

    def on_error(err: OSError) -> None:
        issues.append(
            FileIssue(
                os.path.relpath(err.filename or root, root).replace(os.sep, "/"),
                "walk_error",
                f"{type(err).__name__}: {err.strerror or err}",
            )
        )

    found: List[str] = []
    for dirpath, dirnames, filenames in os.walk(
        root, topdown=True, onerror=on_error, followlinks=cfg.follow_symlinks
    ):
        rel_dir = os.path.relpath(dirpath, root).replace(os.sep, "/")
        rel_dir = "" if rel_dir == "." else rel_dir
        kept = []
        for d in sorted(dirnames):
            rel = f"{rel_dir}/{d}" if rel_dir else d
            if not _is_excluded_dir(d, rel, os.path.join(dirpath, d), cfg):
                kept.append(d)
        dirnames[:] = kept
        for f in sorted(filenames):
            if not f.endswith(cfg.suffixes):
                continue
            full = os.path.join(dirpath, f)
            if os.path.islink(full) and not cfg.follow_symlinks:
                continue
            rel = f"{rel_dir}/{f}" if rel_dir else f
            if any(fnmatch.fnmatchcase(rel, pat) for pat in cfg.exclude_globs):
                continue
            found.append(rel)
    found.sort()
    return found, issues


def discover_source_files(root: str, config: Optional[DiscoveryConfig] = None) -> List[str]:
    """Repo-relative POSIX paths of all supported source files under ``root``, sorted."""
    return _discover(str(root), config or DiscoveryConfig())[0]


def discover_python_files(root: str, config: Optional[DiscoveryConfig] = None) -> List[str]:
    """Backwards-compatible alias for discovering files under ``root``."""
    return _discover(str(root), config or DiscoveryConfig())[0]


def decode_source(data: bytes, language: str = "python") -> str:
    """Decode source bytes (PEP 263 BOM/cookie for Python; UTF-8 with BOM strip for others)."""
    if language == "python":
        encoding, _ = tokenize.detect_encoding(_line_reader(data))
        return data.decode(encoding)
    if data.startswith(b"\xef\xbb\xbf"):
        return data[3:].decode("utf-8")
    return data.decode("utf-8")


def _line_reader(data: bytes):
    lines = iter(data.splitlines(keepends=True))
    return lambda: next(lines, b"")


def _resolve_repository_edges(index: RepositoryIndex) -> List[GraphEdge]:
    """Resolve cross-file `GraphEdge.target_id` references across all indexed modules and entities."""
    symbol_table: Dict[str, str] = {}
    for m in index.modules:
        if m.module_name:
            symbol_table[m.module_name] = m.id
    for e in index.entities:
        symbol_table.setdefault(e.name, e.id)
        symbol_table[e.local_qualname] = e.id
        symbol_table[e.qualified_name] = e.id

    resolved_edges: List[GraphEdge] = []
    for fi in index.files:
        file_resolved: List[GraphEdge] = []
        for edge in fi.edges:
            tid = edge.target_id or symbol_table.get(edge.target_name)
            if tid is None and "." in edge.target_name:
                short = edge.target_name.split(".")[-1]
                tid = symbol_table.get(short)
            new_edge = GraphEdge(
                source_id=edge.source_id,
                target_name=edge.target_name,
                kind=edge.kind,
                file_path=edge.file_path,
                line=edge.line,
                target_id=tid,
            )
            file_resolved.append(new_edge)
            resolved_edges.append(new_edge)
        fi.edges = file_resolved
    return resolved_edges


def index_repository(
    root: str,
    discovery: Optional[DiscoveryConfig] = None,
    chunker: Optional[ChunkerConfig] = None,
) -> RepositoryIndex:
    """Index every supported source file under ``root``. Deterministic; never modifies ``root``."""
    root = str(root)
    discovery = discovery or DiscoveryConfig()
    chunker = chunker or ChunkerConfig()
    paths, issues = _discover(root, discovery)
    index = RepositoryIndex(issues=list(issues))
    for rel in paths:
        full = os.path.join(root, *rel.split("/"))
        try:
            data = _read_file_bytes(full)
        except OSError as exc:
            index.issues.append(FileIssue(rel, "read_error", f"{type(exc).__name__}: {exc.strerror or exc}"))
            continue
        if discovery.max_file_bytes is not None and len(data) > discovery.max_file_bytes:
            index.issues.append(FileIssue(rel, "too_large", f"{len(data)} bytes > {discovery.max_file_bytes}"))
            continue
        lang = detect_language(rel)
        try:
            source = decode_source(data, lang)
        except (SyntaxError, UnicodeDecodeError, LookupError, ValueError) as exc:
            index.issues.append(FileIssue(rel, "decode_error", f"{type(exc).__name__}: {exc}"))
            continue
        try:
            fi = chunk_source(
                source,
                rel,
                chunker,
                module_name_from_path(rel, discovery.source_roots),
                language=lang,
            )
        except Exception as exc:
            index.issues.append(FileIssue(rel, "internal_error", f"{type(exc).__name__}: {exc}"))
            continue
        index.files.append(fi)
        if fi.module.status != "ok":
            index.issues.append(FileIssue(rel, "syntax_error", fi.module.error or "syntax error"))
    index.edges = _resolve_repository_edges(index)
    return index
