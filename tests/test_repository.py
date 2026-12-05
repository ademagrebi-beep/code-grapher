import _bootstrap  # noqa: F401

import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

from code_indexer import ChunkerConfig, ChunkType, DiscoveryConfig, discover_python_files, index_repository
from code_indexer import repository
from code_indexer.parser import split_lines

FIXTURE_REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "sample_repo")


class TempRepo:
    """Context manager building a throwaway repository from {relpath: str|bytes}."""

    def __init__(self, files):
        self.files = files

    def __enter__(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        for rel, content in self.files.items():
            path = os.path.join(self.root, *rel.split("/"))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            mode = "wb" if isinstance(content, bytes) else "w"
            kwargs = {} if isinstance(content, bytes) else {"encoding": "utf-8", "newline": ""}
            with open(path, mode, **kwargs) as fh:
                fh.write(content)
        return self

    def __exit__(self, *exc):
        self._tmp.cleanup()


def snapshot(root):
    out = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames + filenames:
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root)
            if os.path.isfile(p):
                with open(p, "rb") as fh:
                    out[rel] = (hashlib.sha256(fh.read()).hexdigest(), os.stat(p).st_mtime_ns)
            else:
                out[rel] = None
    return out


class DiscoveryTests(unittest.TestCase):
    TREE = {
        "app/main.py": "x = 1\n",
        "app/sub/helper.py": "y = 2\n",
        "app/notes.txt": "not python",
        ".git/hooks/pre-commit.py": "1\n",
        "app/__pycache__/main.cpython-312.py": "1\n",
        "venv/lib/site.py": "1\n",
        "myenv/pyvenv.cfg": "home = /usr\n",
        "myenv/lib/thing.py": "1\n",
        "node_modules/pkg/index.py": "1\n",
        "build/lib/gen.py": "1\n",
        "dist/pkg.py": "1\n",
        "pkg.egg-info/PKG.py": "1\n",
        ".tox/py312/x.py": "1\n",
        "docs/conf.py": "1\n",
        "app/api_pb2.py": "1\n",
        "top.py": "z = 3\n",
    }

    def test_default_exclusions_and_sorted_output(self):
        with TempRepo(self.TREE) as r:
            files = discover_python_files(r.root)
        self.assertEqual(files, ["app/api_pb2.py", "app/main.py", "app/sub/helper.py", "docs/conf.py", "top.py"])

    def test_virtualenv_detected_by_pyvenv_cfg_regardless_of_name(self):
        with TempRepo(self.TREE) as r:
            self.assertNotIn("myenv/lib/thing.py", discover_python_files(r.root))
            files = discover_python_files(r.root, DiscoveryConfig(detect_virtualenvs=False))
            self.assertIn("myenv/lib/thing.py", files)

    def test_extra_excluded_dirs_and_globs(self):
        cfg = DiscoveryConfig(extra_exclude_dirs=frozenset({"docs", "sub"}), exclude_globs=("*_pb2.py",))
        with TempRepo(self.TREE) as r:
            files = discover_python_files(r.root, cfg)
        self.assertEqual(files, ["app/main.py", "top.py"])

    def test_path_glob_exclusion(self):
        with TempRepo(self.TREE) as r:
            files = discover_python_files(r.root, DiscoveryConfig(exclude_globs=("app/sub*", "docs/*")))
        self.assertEqual(files, ["app/api_pb2.py", "app/main.py", "top.py"])

    def test_replacing_default_excludes_keeps_a_package_named_build(self):
        cfg = DiscoveryConfig(exclude_dirs=frozenset({".git", "__pycache__"}))
        with TempRepo({"build/real.py": "x = 1\n", ".git/x.py": "1\n"}) as r:
            self.assertEqual(discover_python_files(r.root, cfg), ["build/real.py"])

    def test_symlinks_are_not_followed_by_default(self):
        with TempRepo({"real.py": "x = 1\n", "d/inner.py": "y = 1\n"}) as r:
            try:
                os.symlink(os.path.join(r.root, "real.py"), os.path.join(r.root, "link.py"))
                os.symlink(os.path.join(r.root, "d"), os.path.join(r.root, "dlink"))
            except (OSError, NotImplementedError):
                self.skipTest("symlinks unavailable")
            self.assertEqual(discover_python_files(r.root), ["d/inner.py", "real.py"])

    def test_root_must_be_a_directory(self):
        with self.assertRaises(NotADirectoryError):
            discover_python_files(os.path.join(FIXTURE_REPO, "does-not-exist"))


class IndexingTests(unittest.TestCase):
    def test_source_roots_shape_module_and_qualified_names(self):
        files = {"src/pkg/__init__.py": "", "src/pkg/mod.py": "def f():\n    pass\n"}
        with TempRepo(files) as r:
            idx = index_repository(r.root, DiscoveryConfig(source_roots=("src",)))
        names = {m.file_path: m.module_name for m in idx.modules}
        self.assertEqual(names, {"src/pkg/__init__.py": "pkg", "src/pkg/mod.py": "pkg.mod"})
        (chunk,) = [c for c in idx.chunks if c.file_path == "src/pkg/mod.py"]
        self.assertEqual(chunk.qualified_name, "pkg.mod.f")
        self.assertEqual(chunk.id, "src/pkg/mod.py::f@whole")  # IDs keep the real relative path

    def test_syntax_error_does_not_stop_indexing_and_text_is_kept(self):
        files = {"a_good.py": "def ok():\n    return 1\n", "b_bad.py": "def broken(:\n", "c_good.py": "X = 1\n"}
        with TempRepo(files) as r:
            idx = index_repository(r.root)
        self.assertEqual([m.file_path for m in idx.modules], ["a_good.py", "b_bad.py", "c_good.py"])
        self.assertEqual([(i.file_path, i.kind) for i in idx.issues], [("b_bad.py", "syntax_error")])
        bad = [c for c in idx.chunks if c.file_path == "b_bad.py"]
        self.assertEqual([c.chunk_type for c in bad], [ChunkType.UNPARSED])
        self.assertEqual(bad[0].text, "def broken(:\n")

    def test_invalid_encoding_is_reported_and_skipped(self):
        files = {
            "good.py": "x = 1\n",
            "bad_utf8.py": b"# comment\nname = '\xff\xfe\xfa'\n",
            "bad_cookie.py": b"# -*- coding: no-such-codec -*-\nx = 1\n",
        }
        with TempRepo(files) as r:
            idx = index_repository(r.root)
        self.assertEqual([m.file_path for m in idx.modules], ["good.py"])
        self.assertEqual(sorted((i.file_path, i.kind) for i in idx.issues),
                         [("bad_cookie.py", "decode_error"), ("bad_utf8.py", "decode_error")])

    def test_declared_encoding_and_bom_are_honoured(self):
        latin = "# -*- coding: latin-1 -*-\nname = 'caf\u00e9'\n".encode("latin-1")
        bom = b"\xef\xbb\xbfx = 1\n"
        with TempRepo({"latin.py": latin, "bom.py": bom}) as r:
            idx = index_repository(r.root)
        texts = {c.file_path: c.text for c in idx.chunks}
        self.assertIn("caf\u00e9", texts["latin.py"])
        self.assertEqual(texts["bom.py"], "x = 1\n")  # BOM is not source text
        self.assertEqual(idx.issues, [])

    def test_unreadable_file_is_reported_and_others_still_indexed(self):
        real_read = repository._read_file_bytes

        def flaky(path):
            if path.endswith("secret.py"):
                raise PermissionError(13, "Permission denied", path)
            return real_read(path)

        with TempRepo({"secret.py": "x = 1\n", "open.py": "y = 2\n"}) as r:
            with mock.patch.object(repository, "_read_file_bytes", flaky):
                idx = index_repository(r.root)
        self.assertEqual([m.file_path for m in idx.modules], ["open.py"])
        self.assertEqual([(i.file_path, i.kind) for i in idx.issues], [("secret.py", "read_error")])

    def test_unexpected_internal_error_is_contained(self):
        with TempRepo({"a.py": "x = 1\n", "b.py": "y = 2\n"}) as r:
            real = repository.chunk_source

            def boom(source, rel, *a, **k):
                if rel == "a.py":
                    raise RuntimeError("bug")
                return real(source, rel, *a, **k)

            with mock.patch.object(repository, "chunk_source", boom):
                idx = index_repository(r.root)
        self.assertEqual([m.file_path for m in idx.modules], ["b.py"])
        self.assertEqual([(i.file_path, i.kind) for i in idx.issues], [("a.py", "internal_error")])

    def test_oversized_files_are_skipped_and_reported(self):
        with TempRepo({"big.py": "x = 1\n" * 100, "small.py": "y = 1\n"}) as r:
            idx = index_repository(r.root, DiscoveryConfig(max_file_bytes=100))
        self.assertEqual([m.file_path for m in idx.modules], ["small.py"])
        self.assertEqual([(i.file_path, i.kind) for i in idx.issues], [("big.py", "too_large")])

    def test_indexing_never_modifies_the_repository(self):
        with TempRepo({"a.py": "def f():\n    pass\n", "bad.py": "def (:\n", "pkg/b.py": "X = 1\n"}) as r:
            before = snapshot(r.root)
            index_repository(r.root, chunker=ChunkerConfig(max_chunk_size=10))
            self.assertEqual(snapshot(r.root), before)

    def test_empty_repository(self):
        with TempRepo({"notes.txt": "hi"}) as r:
            idx = index_repository(r.root)
        self.assertEqual((idx.files, idx.issues), ([], []))

    def test_empty_and_import_only_files_in_a_repository(self):
        with TempRepo({"empty.py": "", "imports.py": "import os\n"}) as r:
            idx = index_repository(r.root)
        self.assertEqual({m.file_path: len(m.chunk_ids) for m in idx.modules}, {"empty.py": 0, "imports.py": 1})


class SampleRepositoryTests(unittest.TestCase):
    def test_end_to_end_structure(self):
        idx = index_repository(FIXTURE_REPO)
        self.assertEqual([m.module_name for m in idx.modules], ["pkg", "pkg.core", "pkg.util"])
        self.assertEqual(idx.issues, [])
        chunks = idx.chunk_map()
        self.assertEqual(
            [c.id for c in idx.chunks if c.file_path == "pkg/core.py"],
            ["pkg/core.py::<module>@code.1", "pkg/core.py::Account@whole", "pkg/core.py::transfer@whole"],
        )
        transfer = chunks["pkg/core.py::transfer@whole"]
        self.assertEqual(transfer.qualified_name, "pkg.core.transfer")
        self.assertEqual([d.qualified_name for d in transfer.metadata.contained_definitions], ["pkg.core.transfer.check"])
        account = chunks["pkg/core.py::Account@whole"]
        self.assertTrue(account.text.startswith("@dataclass\nclass Account:"))
        self.assertEqual([i.bound_name for i in account.metadata.candidate_imports], ["dataclass"])  # `log` is a variable, not an import
        audit = {e.local_qualname: e for e in idx.entities}["Account.audit"]
        self.assertTrue(audit.is_async)

    def test_every_chunk_text_matches_the_file_on_disk(self):
        idx = index_repository(FIXTURE_REPO)
        for c in idx.chunks:
            with open(os.path.join(FIXTURE_REPO, *c.file_path.split("/")), encoding="utf-8", newline="") as fh:
                lines = split_lines(fh.read())
            self.assertEqual(c.text, "".join(lines[c.start_line - 1:c.end_line]), c.id)

    def test_repeated_indexing_is_deterministic(self):
        cfg = ChunkerConfig(max_chunk_size=150)
        a = json.dumps(index_repository(FIXTURE_REPO, chunker=cfg).to_dict(), sort_keys=False)
        b = json.dumps(index_repository(FIXTURE_REPO, chunker=cfg).to_dict(), sort_keys=False)
        self.assertEqual(a, b)

    def test_small_limit_on_real_files_keeps_ids_unique_and_parents_valid(self):
        idx = index_repository(FIXTURE_REPO, chunker=ChunkerConfig(max_chunk_size=60))
        ids = [c.id for c in idx.chunks]
        self.assertEqual(len(ids), len(set(ids)))
        known = set(ids)
        for c in idx.chunks:
            if c.parent_id:
                self.assertIn(c.parent_id, known)
            for ch in c.child_ids:
                self.assertIn(ch, known)


if __name__ == "__main__":
    unittest.main()
