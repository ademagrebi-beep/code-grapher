"""Configuration objects for repository discovery and syntax-aware chunking."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Optional, Protocol, Tuple


class SizeMeasure(Protocol):
    """How chunk size is measured.

    ``unit`` is recorded in every chunk's metadata so a character count is never
    mistaken for a token count. To use a real tokenizer, wrap its counting
    function in :class:`CallableSizeMeasure` (or implement this protocol).
    """

    unit: str

    def measure(self, text: str) -> int: ...


@dataclass(frozen=True)
class CharSizeMeasure:
    """Default measure: number of characters (explicitly *not* tokens)."""

    unit: str = "chars"

    def measure(self, text: str) -> int:
        return len(text)


@dataclass(frozen=True)
class CallableSizeMeasure:
    """Adapter for any ``text -> int`` function, e.g. a tokenizer's token counter.

    ``unit`` is mandatory (e.g. ``"tokens:cl100k_base"``) so the metadata stays honest.
    The measure is assumed to be monotone: appending text never decreases the size.
    """

    count: Callable[[str], int]
    unit: str

    def measure(self, text: str) -> int:
        return int(self.count(text))


@dataclass(frozen=True)
class ChunkerConfig:
    """Chunking parameters.

    max_chunk_size: soft limit in ``size_measure.unit``. A definition that fits is kept
        whole (unless ``split_classes_into_methods=True`` for a class/type); a larger
        one is split into a HEADER chunk plus BODY and member chunks.
    min_piece_fill: when splitting an over-limit run of statements, prefer the
        *shallowest* statement boundary that leaves a piece at least this fraction
        of the limit; otherwise take the furthest boundary that fits.
    include_leading_comments: attach comment/doc lines directly above a definition
        (same indentation, no blank line between) to that definition's chunk.
    split_classes_into_methods: when True, classes/structs/interfaces/impls that contain
        methods are always decomposed into a HEADER chunk plus individual METHOD chunks
        even when the whole class fits under ``max_chunk_size`` (ideal for fine-grained
        method-level vector retrieval). Defaults to False for partition compactness.
    """

    max_chunk_size: int = 4000
    size_measure: SizeMeasure = field(default_factory=CharSizeMeasure)
    min_piece_fill: float = 0.5
    include_leading_comments: bool = True
    split_classes_into_methods: bool = False

    def __post_init__(self) -> None:
        if self.max_chunk_size < 1:
            raise ValueError("max_chunk_size must be >= 1")
        if not 0.0 <= self.min_piece_fill <= 1.0:
            raise ValueError("min_piece_fill must be within [0, 1]")


DEFAULT_EXCLUDE_DIRS: FrozenSet[str] = frozenset(
    {
        ".git", ".hg", ".svn", "__pycache__", ".venv", "venv", ".tox", ".nox",
        ".eggs", "*.egg-info", ".mypy_cache", ".pytest_cache", ".ruff_cache",
        ".ipynb_checkpoints", "node_modules", "site-packages", "__pypackages__",
        "build", "dist", "target", "out", "bin", "obj", "vendor", ".next", ".nuxt",
        ".gradle", ".cargo", "htmlcov", ".cache", ".idea", ".vscode",
    }
)

# Extension -> canonical language name for all supported languages out of the box
EXTENSION_TO_LANGUAGE: Dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hh": "cpp",
    ".cs": "csharp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".dart": "dart",
    ".lua": "lua",
    ".ex": "elixir",
    ".exs": "elixir",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".sql": "sql",
    ".zig": "zig",
    ".sol": "solidity",
}

DEFAULT_SUFFIXES: Tuple[str, ...] = tuple(EXTENSION_TO_LANGUAGE.keys())


@dataclass(frozen=True)
class DiscoveryConfig:
    """Which files to index across a repository.

    exclude_dirs: directory *names* (fnmatch patterns allowed) skipped anywhere in the
        tree. Replace to drop the defaults (e.g. a real package called ``build``).
    extra_exclude_dirs: added to ``exclude_dirs`` (the usual way to extend).
    exclude_globs: fnmatch patterns against the repo-relative POSIX path of any
        directory or file, e.g. ``"docs/*"`` or ``"*_pb2.py"``.
    detect_virtualenvs: skip any directory containing ``pyvenv.cfg`` whatever its name.
    source_roots: repo-relative dirs stripped from module names (``("src",)`` makes
        ``src/pkg/mod.py`` -> ``pkg.mod``).
    suffixes: file extensions to index. Defaults to all 20+ supported languages
        (pass ``(".py",)`` to restrict to Python only).
    max_file_bytes: larger files are skipped and reported (None disables the check).
    """

    exclude_dirs: FrozenSet[str] = DEFAULT_EXCLUDE_DIRS
    extra_exclude_dirs: FrozenSet[str] = frozenset()
    exclude_globs: Tuple[str, ...] = ()
    detect_virtualenvs: bool = True
    follow_symlinks: bool = False
    suffixes: Tuple[str, ...] = DEFAULT_SUFFIXES
    source_roots: Tuple[str, ...] = ()
    max_file_bytes: Optional[int] = 2_000_000

    @property
    def all_exclude_dirs(self) -> FrozenSet[str]:
        return frozenset(self.exclude_dirs) | frozenset(self.extra_exclude_dirs)
