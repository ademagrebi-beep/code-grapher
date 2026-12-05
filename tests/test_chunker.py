import _bootstrap  # noqa: F401

import json
import textwrap
import unittest

from support import assert_partition

from code_indexer import (
    CallableSizeMeasure,
    ChunkerConfig,
    ChunkStrategy,
    ChunkType,
    chunk_source,
)

SMALL = ChunkerConfig(max_chunk_size=120)


def src_of(text):
    return textwrap.dedent(text).lstrip("\n")


def run(text, config=None, path="pkg/mod.py", module="pkg.mod"):
    source = src_of(text)
    fi = chunk_source(source, path, config, module)
    return source, fi


def by_id(fi):
    return {c.id: c for c in fi.chunks}


def kinds(fi):
    return [(c.chunk_type.value, c.start_line, c.end_line) for c in fi.chunks]


class BasicStructureTests(unittest.TestCase):
    def test_simple_module_multiple_functions(self):
        source, fi = run('''
            """Module doc."""
            import os

            LIMIT = 3


            def one():
                return 1


            def two(x):
                return x * LIMIT
        ''')
        assert_partition(self, source, fi)
        self.assertEqual(kinds(fi), [("module_code", 1, 4), ("function", 7, 8), ("function", 11, 12)])
        one, two = fi.chunks[1], fi.chunks[2]
        self.assertEqual(one.text, "def one():\n    return 1\n")
        self.assertEqual(one.id, "pkg/mod.py::one@whole")
        self.assertEqual(one.qualified_name, "pkg.mod.one")
        self.assertEqual(two.qualified_name, "pkg.mod.two")
        self.assertEqual(two.metadata.strategy, ChunkStrategy.COMPLETE_ENTITY)
        self.assertEqual(two.metadata.signature, "def two(x)")
        self.assertEqual(fi.chunks[0].entity_id, "pkg/mod.py::<module>")

    def test_module_level_info_and_imports(self):
        source, fi = run('''
            """Doc."""
            import os
            from typing import List
        ''')
        assert_partition(self, source, fi)
        self.assertEqual(fi.module.docstring, "Doc.")
        self.assertEqual([i.bound_name for i in fi.module.imports], ["os", "List"])
        self.assertEqual(fi.module.line_count, 3)
        self.assertEqual(kinds(fi), [("module_code", 1, 3)])

    def test_class_with_methods_is_one_chunk_listing_its_members(self):
        source, fi = run('''
            class Greeter:
                """Says hi."""

                def hello(self):
                    return "hi"

                def bye(self):
                    return "bye"
        ''')
        assert_partition(self, source, fi)
        self.assertEqual(len(fi.chunks), 1)
        c = fi.chunks[0]
        self.assertEqual(c.chunk_type, ChunkType.CLASS)
        self.assertEqual(c.text, source.rstrip("\n") + "\n")
        self.assertEqual([d.qualified_name for d in c.metadata.contained_definitions],
                         ["pkg.mod.Greeter.hello", "pkg.mod.Greeter.bye"])
        # Logical entities still exist separately and point at the chunk that holds them.
        ents = {e.local_qualname: e for e in fi.entities}
        self.assertEqual(ents["Greeter.hello"].primary_chunk_id, c.id)
        self.assertEqual(ents["Greeter.hello"].chunk_ids, [c.id])

    def test_nested_function_kept_inside_enclosing_chunk_but_distinguished(self):
        source, fi = run('''
            def outer(x):
                def inner(y):
                    return y + 1
                return inner(x)
        ''')
        assert_partition(self, source, fi)
        self.assertEqual(len(fi.chunks), 1)
        c = fi.chunks[0]
        self.assertEqual(c.chunk_type, ChunkType.FUNCTION)
        self.assertEqual(c.qualified_name, "pkg.mod.outer")
        (d,) = c.metadata.contained_definitions
        self.assertEqual((d.qualified_name, d.start_line, d.end_line), ("pkg.mod.outer.inner", 2, 3))
        inner = {e.local_qualname: e for e in fi.entities}["outer.inner"]
        self.assertEqual(inner.parent_entity_id, "pkg/mod.py::outer")
        self.assertEqual(inner.enclosing_function, "pkg.mod.outer")

    def test_decorators_async_and_leading_comments(self):
        source, fi = run('''
            import functools

            # cached helper
            # (keep in sync with docs)
            @functools.lru_cache(maxsize=None)
            @other
            async def fetch(url):
                return url

            # detached comment

            def plain():
                pass
        ''')
        assert_partition(self, source, fi)
        fetch = [c for c in fi.chunks if c.qualified_name == "pkg.mod.fetch"][0]
        self.assertEqual((fetch.start_line, fetch.end_line), (3, 8))
        self.assertTrue(fetch.text.startswith("# cached helper\n# (keep in sync with docs)\n@functools.lru_cache"))
        self.assertIn("async def fetch(url):", fetch.text)
        ent = {e.local_qualname: e for e in fi.entities}["fetch"]
        self.assertTrue(ent.is_async)
        self.assertEqual((ent.start_line, ent.def_line), (5, 7))  # exact AST range excludes comments
        # The comment separated by a blank line is NOT attached to plain(); it is not lost either.
        plain = [c for c in fi.chunks if c.qualified_name == "pkg.mod.plain"][0]
        self.assertEqual(plain.start_line, 12)
        detached = [c for c in fi.chunks if "detached comment" in c.text]
        self.assertEqual(len(detached), 1)
        self.assertEqual(detached[0].chunk_type, ChunkType.MODULE_CODE)

    def test_leading_comment_attachment_can_be_disabled(self):
        source, fi = run("# note\ndef f():\n    pass\n", ChunkerConfig(include_leading_comments=False))
        assert_partition(self, source, fi)
        self.assertEqual(kinds(fi), [("module_code", 1, 1), ("function", 2, 3)])

    def test_comment_belonging_to_previous_body_is_not_stolen(self):
        source, fi = run('''
            def a():
                x = 1
                # trailing note inside a's body region
            def b():
                pass
        ''')
        assert_partition(self, source, fi)
        b = [c for c in fi.chunks if c.qualified_name == "pkg.mod.b"][0]
        self.assertEqual(b.start_line, 4)  # indentation differs, so the comment is not attached to b

    def test_one_line_functions_and_classes(self):
        source, fi = run('''
            def f(): return 1
            class E(Exception): pass
            g = lambda: 2
        ''')
        assert_partition(self, source, fi)
        self.assertEqual(kinds(fi), [("function", 1, 1), ("class", 2, 2), ("module_code", 3, 3)])

    def test_method_chunk_type_and_defs_inside_if_stay_in_module_code(self):
        source, fi = run('''
            import sys

            class C:
                def m(self):
                    pass

            if sys.platform == "win32":
                def helper():
                    return 1
            else:
                def helper():
                    return 2
        ''')
        assert_partition(self, source, fi)
        self.assertEqual([c.chunk_type.value for c in fi.chunks], ["module_code", "class", "module_code"])
        tail = fi.chunks[2]
        self.assertEqual(len(tail.metadata.contained_definitions), 2)
        helpers = [e for e in fi.entities if e.name == "helper"]
        self.assertEqual([e.primary_chunk_id for e in helpers], [tail.id, tail.id])
        self.assertEqual(helpers[1].id, "pkg/mod.py::helper#2")


class EdgeFileTests(unittest.TestCase):
    def test_empty_and_whitespace_only_files_have_no_chunks(self):
        for text in ("", "\n", "   \n\n\t\n"):
            fi = chunk_source(text, "e.py", None, "e")
            self.assertEqual(fi.chunks, [])
            self.assertEqual(fi.module.status, "ok")
            assert_partition(self, text, fi)

    def test_import_only_file(self):
        source, fi = run("import os\nimport sys\nfrom a import b\n")
        assert_partition(self, source, fi)
        self.assertEqual(kinds(fi), [("module_code", 1, 3)])
        self.assertEqual(fi.entities, [])

    def test_statements_only_and_comment_only_files(self):
        for text in ("X = 1\nY = X + 1\n", "# just a comment\n"):
            fi = chunk_source(text, "s.py", None, "s")
            assert_partition(self, text, fi)
            self.assertEqual(len(fi.chunks), 1)
            self.assertEqual(fi.chunks[0].text, text)

    def test_file_without_trailing_newline_and_crlf_are_exact(self):
        source = "def f():\r\n    return 1\r\n\r\ndef g():\r\n    return 2"
        fi = chunk_source(source, "w.py", None, "w")
        assert_partition(self, source, fi)
        self.assertEqual(fi.chunks[0].text, "def f():\r\n    return 1\r\n")
        self.assertEqual(fi.chunks[1].text, "def g():\r\n    return 2")

    def test_syntax_error_file_keeps_all_text_as_unparsed_chunks(self):
        source = "def ok():\n    return 1\n\ndef broken(:\n    pass\n"
        fi = chunk_source(source, "bad.py", None, "bad")
        assert_partition(self, source, fi)
        self.assertEqual(fi.module.status, "syntax_error")
        self.assertEqual([c.chunk_type for c in fi.chunks], [ChunkType.UNPARSED])
        self.assertEqual(fi.chunks[0].text, source)
        self.assertEqual(fi.chunks[0].metadata.strategy, ChunkStrategy.UNPARSED_FALLBACK)
        self.assertEqual(fi.entities, [])

    def test_large_syntax_error_file_splits_at_blank_line_boundaries(self):
        blocks = ["def f%d(x):\n    return x +\n" % i for i in range(30)]
        source = "\n".join(blocks)
        fi = chunk_source(source, "bad.py", ChunkerConfig(max_chunk_size=200), "bad")
        assert_partition(self, source, fi)
        self.assertGreater(len(fi.chunks), 3)
        for c in fi.chunks:
            self.assertLessEqual(len(c.text), 200)
            self.assertTrue(c.text.startswith("def f"), "pieces should start at a top-level block")


class OversizedTests(unittest.TestCase):
    FUNC = '''
        @decorator
        def big(a, b):
            """Docstring for big."""
            first = a + b
            second = first * 2
            if second > 10:
                third = second - 10
                return third
            for i in range(a):
                b += i
            return b
    '''

    def test_oversized_function_splits_into_header_and_body_statements(self):
        source, fi = run(self.FUNC, ChunkerConfig(max_chunk_size=110))
        assert_partition(self, source, fi)
        head = fi.chunks[0]
        self.assertEqual(head.chunk_type, ChunkType.HEADER)
        self.assertEqual(head.id, "pkg/mod.py::big@header.1")
        self.assertEqual(head.text, '@decorator\ndef big(a, b):\n    """Docstring for big."""\n')
        self.assertTrue(all(c.chunk_type is ChunkType.BODY for c in fi.chunks[1:]))
        self.assertEqual(head.child_ids, [c.id for c in fi.chunks[1:]])
        for c in fi.chunks[1:]:
            self.assertEqual(c.parent_id, head.id)
            self.assertEqual(c.qualified_name, "pkg.mod.big")
            self.assertEqual(c.metadata.signature, "def big(a, b)")  # context travels with each part
        for c in fi.chunks:
            self.assertLessEqual(c.metadata.size, 110)
            self.assertFalse(c.metadata.exceeds_limit)
        # Whole statements only: the `if` block stays intact when it fits.
        self.assertTrue(any("    if second > 10:" in c.text and "return third" in c.text for c in fi.chunks))
        self.assertEqual({c.metadata.strategy for c in fi.chunks[1:]}, {ChunkStrategy.STATEMENT_SPLIT})
        ent = fi.entities[0]
        self.assertEqual(ent.chunk_ids, [c.id for c in fi.chunks])
        self.assertEqual(ent.primary_chunk_id, head.id)

    def test_reassembling_chunks_reproduces_source_modulo_blank_lines(self):
        source, fi = run(self.FUNC, ChunkerConfig(max_chunk_size=110))
        self.assertEqual("".join(c.text for c in fi.chunks), source)  # no blank lines in this fixture

    def test_oversized_class_splits_into_header_members_and_class_body(self):
        source, fi = run('''
            class Service(Base):
                """Service docs."""

                retries = 3
                timeout = 30

                def start(self):
                    return "starting"

                def stop(self):
                    return "stopping"

                limit = 10

                @property
                def name(self):
                    return "service"
        ''', ChunkerConfig(max_chunk_size=100))
        assert_partition(self, source, fi)
        head = fi.chunks[0]
        self.assertEqual((head.id, head.chunk_type), ("pkg/mod.py::Service@header.1", ChunkType.HEADER))
        self.assertEqual(head.text, 'class Service(Base):\n    """Service docs."""\n')
        got = [(c.id.split("::")[1], c.chunk_type.value, c.parent_id == head.id) for c in fi.chunks[1:]]
        self.assertEqual(got, [
            ("Service@body.1", "body", True),       # retries / timeout
            ("Service.start@whole", "method", True),
            ("Service.stop@whole", "method", True),
            ("Service@body.2", "body", True),       # limit = 10
            ("Service.name@whole", "method", True),
        ])
        self.assertEqual(len(head.child_ids), 5)
        method = by_id(fi)["pkg/mod.py::Service.start@whole"]
        self.assertEqual(method.metadata.enclosing_class, "pkg.mod.Service")
        self.assertEqual(method.qualified_name, "pkg.mod.Service.start")
        # The class entity maps to every chunk it spans; each method to its own chunk.
        ents = {e.local_qualname: e for e in fi.entities}
        self.assertEqual(ents["Service"].chunk_ids, [c.id for c in fi.chunks])
        self.assertEqual(ents["Service.start"].chunk_ids, [method.id])

    def test_nested_defs_of_oversized_function_become_children_of_its_header(self):
        source, fi = run('''
            def outer(items):
                """Outer docs."""
                total = 0

                def helper(x):
                    return x * 2

                for item in items:
                    total += helper(item)
                return total
        ''', ChunkerConfig(max_chunk_size=90))
        assert_partition(self, source, fi)
        c = by_id(fi)
        head = c["pkg/mod.py::outer@header.1"]
        helper = c["pkg/mod.py::outer.helper@whole"]
        self.assertEqual(helper.parent_id, head.id)
        self.assertEqual(helper.chunk_type, ChunkType.FUNCTION)
        self.assertEqual(helper.metadata.enclosing_function, "pkg.mod.outer")
        self.assertIn(helper.id, head.child_ids)
        # The nested code is not duplicated in any outer-function chunk.
        for ch in fi.chunks:
            if ch is not helper:
                self.assertNotIn("def helper", ch.text)

    def test_oversized_inner_function_inside_oversized_class_nests_two_levels(self):
        body = "".join(f"        v{i} = {i}\n" for i in range(12))
        source = "class K:\n    '''doc'''\n    def big(self):\n" + body + "    def small(self):\n        pass\n"
        fi = chunk_source(source, "k.py", ChunkerConfig(max_chunk_size=100), "k")
        assert_partition(self, source, fi)
        c = by_id(fi)
        self.assertEqual(c["k.py::K.big@header.1"].parent_id, "k.py::K@header.1")
        self.assertTrue(all(ch.parent_id == "k.py::K.big@header.1" for ch in fi.chunks if ch.id.startswith("k.py::K.big@body")))
        self.assertEqual(c["k.py::K.small@whole"].parent_id, "k.py::K@header.1")

    def test_giant_single_statement_is_split_by_lines_and_flagged(self):
        items = ",\n".join(f"    {i}" for i in range(60))
        source = f"DATA = [\n{items},\n]\n"
        fi = chunk_source(source, "d.py", ChunkerConfig(max_chunk_size=60), "d")
        assert_partition(self, source, fi)
        self.assertGreater(len(fi.chunks), 3)
        for c in fi.chunks:
            self.assertEqual(c.metadata.strategy, ChunkStrategy.LINE_SPLIT)
            self.assertLessEqual(len(c.text), 60)
        self.assertFalse(all(c.metadata.parses_standalone for c in fi.chunks))
        self.assertEqual("".join(c.text for c in fi.chunks), source)

    def test_long_comment_block_is_split_at_blank_lines_not_mid_paragraph(self):
        paragraphs = ["\n".join(f"# paragraph {p} line {i} with some words" for i in range(3)) for p in range(8)]
        source = "\n\n".join(paragraphs) + "\nx = 1\n"
        fi = chunk_source(source, "c.py", ChunkerConfig(max_chunk_size=260), "c")
        assert_partition(self, source, fi)
        self.assertGreater(len(fi.chunks), 2)
        for c in fi.chunks:
            self.assertLessEqual(len(c.text), 260)
            self.assertEqual(c.metadata.strategy, ChunkStrategy.LINE_SPLIT)
            # Only whole paragraphs: as many "line 0" openers as "line 2" closers, none cut in half.
            self.assertTrue(c.text.startswith("# paragraph"))
            self.assertRegex(c.text.splitlines()[0], r"line 0 with")
            self.assertEqual(c.text.count("line 0 with"), c.text.count("line 2 with"))

    def test_single_line_longer_than_limit_is_kept_and_flagged(self):
        source = "X = '" + "a" * 200 + "'\ny = 1\n"
        fi = chunk_source(source, "l.py", ChunkerConfig(max_chunk_size=50), "l")
        assert_partition(self, source, fi)
        long_chunk = fi.chunks[0]
        self.assertTrue(long_chunk.metadata.exceeds_limit)
        self.assertIn("a" * 200, long_chunk.text)

    def test_long_module_level_run_splits_at_statement_boundaries(self):
        source = "".join(f"value_{i} = compute({i})\n" for i in range(40))
        fi = chunk_source(source, "m.py", ChunkerConfig(max_chunk_size=200), "m")
        assert_partition(self, source, fi)
        self.assertGreater(len(fi.chunks), 3)
        for c in fi.chunks:
            self.assertEqual(c.chunk_type, ChunkType.MODULE_CODE)
            self.assertEqual(c.metadata.strategy, ChunkStrategy.STATEMENT_SPLIT)
            self.assertTrue(c.metadata.parses_standalone)
            self.assertLessEqual(len(c.text), 200)
        self.assertEqual([c.id for c in fi.chunks], [f"m.py::<module>@code.{i}" for i in range(1, len(fi.chunks) + 1)])

    def test_big_compound_statement_prefers_shallow_boundaries_and_never_splits_elif(self):
        branches = "".join(
            f"    elif x == {i}:\n        handle_{i}()\n        log({i})\n" for i in range(2, 14)
        )
        source = "def dispatch(x):\n    '''d'''\n    if x == 1:\n        handle_1()\n" + branches + "    return None\n"
        fi = chunk_source(source, "x.py", ChunkerConfig(max_chunk_size=150), "x")
        assert_partition(self, source, fi)
        for c in fi.chunks:
            self.assertFalse(c.text.lstrip().startswith("elif"), "must not start a chunk at an elif")
            self.assertLessEqual(c.metadata.size, 150)
        self.assertEqual("".join(c.text for c in fi.chunks), source)

    def test_size_measure_is_pluggable_and_unit_is_recorded(self):
        text = "def f():\n" + "".join(f"    word_{i} = {i}\n" for i in range(10))
        words = CallableSizeMeasure(lambda t: len(t.split()), unit="words")
        fi = chunk_source(text, "w.py", ChunkerConfig(max_chunk_size=12, size_measure=words), "w")
        assert_partition(self, text, fi)
        self.assertGreater(len(fi.chunks), 1)
        for c in fi.chunks:
            self.assertEqual(c.metadata.size_unit, "words")
            self.assertLessEqual(c.metadata.size, 12)
        default = chunk_source(text, "w.py", None, "w")
        self.assertEqual(default.chunks[0].metadata.size_unit, "chars")
        self.assertEqual(len(default.chunks), 1)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            ChunkerConfig(max_chunk_size=0)
        with self.assertRaises(ValueError):
            ChunkerConfig(min_piece_fill=1.5)


class MetadataTests(unittest.TestCase):
    def test_candidate_imports_are_only_those_whose_names_appear(self):
        source, fi = run('''
            import os
            import json
            from typing import List as L

            def a():
                return os.getcwd()

            def b(x: L[int]):
                return x
        ''')
        c = by_id(fi)
        self.assertEqual([i.bound_name for i in c["pkg/mod.py::a@whole"].metadata.candidate_imports], ["os"])
        self.assertEqual([i.bound_name for i in c["pkg/mod.py::b@whole"].metadata.candidate_imports], ["L"])
        self.assertEqual(c["pkg/mod.py::<module>@code.1"].metadata.candidate_imports, [])

    def test_source_text_is_separate_from_metadata(self):
        source, fi = run("def f():\n    return 1\n")
        d = fi.chunks[0].to_dict()
        self.assertEqual(d["text"], source)
        self.assertNotIn("text", d["metadata"])
        self.assertNotIn("text", fi.chunks[0].to_dict(include_text=False))
        json.dumps(d)  # fully JSON-serialisable

    def test_content_hash_tracks_text(self):
        _, a = run("def f():\n    return 1\n")
        _, b = run("def f():\n    return 1\n")
        _, c = run("def f():\n    return 2\n")
        self.assertEqual(a.chunks[0].metadata.content_hash, b.chunks[0].metadata.content_hash)
        self.assertNotEqual(a.chunks[0].metadata.content_hash, c.chunks[0].metadata.content_hash)


class StableIdTests(unittest.TestCase):
    SOURCE = '''
        import os

        class A:
            def m(self):
                return os.sep

        def f():
            pass
    '''

    def test_ids_and_output_are_identical_across_runs(self):
        s = src_of(self.SOURCE)
        a = chunk_source(s, "p/a.py", SMALL, "p.a")
        b = chunk_source(s, "p/a.py", SMALL, "p.a")
        self.assertEqual(json.dumps([c.to_dict() for c in a.chunks]), json.dumps([c.to_dict() for c in b.chunks]))
        self.assertEqual([e.to_dict() for e in a.entities], [e.to_dict() for e in b.entities])

    def test_ids_survive_line_shifts_and_edits_elsewhere(self):
        before = chunk_source(src_of(self.SOURCE), "p/a.py", None, "p.a")
        shifted = chunk_source("# new header\n\n\n" + src_of(self.SOURCE).replace("pass", "x = 1\n    y = 2"), "p/a.py", None, "p.a")
        self.assertEqual([c.id for c in before.chunks], [c.id for c in shifted.chunks])
        self.assertNotEqual(before.chunks[1].start_line, shifted.chunks[1].start_line)

    def test_ids_do_not_depend_on_absolute_paths(self):
        fi = chunk_source(src_of(self.SOURCE), "p/a.py", None, "p.a")
        for c in fi.chunks:
            self.assertTrue(c.id.startswith("p/a.py::"))
            self.assertFalse(c.id.startswith("/"))
            self.assertEqual(c.file_path, "p/a.py")

    def test_ids_are_unique_within_a_file_even_with_redefinitions(self):
        source, fi = run('''
            def f(): return 1
            def f(): return 2
            class A:
                @property
                def x(self): return 1
                @x.setter
                def x(self, v): pass
        ''')
        assert_partition(self, source, fi)
        ids = [c.id for c in fi.chunks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("pkg/mod.py::f#2@whole", ids)


class NoDuplicationTests(unittest.TestCase):
    def test_partition_invariant_over_assorted_shapes_and_limits(self):
        sources = [
            OversizedTests.FUNC,
            '''
            """Doc."""
            import os

            # c
            @d
            class A(B):
                x = 1
                class Inner:
                    def m(self): return 1
                async def go(self):
                    async with a as b:
                        await b
                @property
                def p(self):
                    return {
                        "a": 1,
                        "b": 2,
                    }

            try:
                import fast
            except ImportError:
                fast = None
            else:
                pass

            if __name__ == "__main__":
                A().go()
            ''',
        ]
        for limit in (30, 60, 90, 150, 400, 4000):
            for text in sources:
                source = src_of(text)
                fi = chunk_source(source, "z.py", ChunkerConfig(max_chunk_size=limit), "z")
                assert_partition(self, source, fi)
                for c in fi.chunks:
                    if not c.metadata.exceeds_limit:
                        self.assertLessEqual(c.metadata.size, limit)


if __name__ == "__main__":
    unittest.main()
