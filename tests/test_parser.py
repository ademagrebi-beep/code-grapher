import _bootstrap  # noqa: F401

import ast
import textwrap
import unittest

from support import assert_partition
from test_repository import TempRepo

from code_indexer import (
    ChunkerConfig,
    ChunkType,
    EntityKind,
    chunk_source,
    detect_language,
    index_repository,
)
from code_indexer.parser import module_name_from_path, parse_source, split_lines


def parse(src, path="pkg/mod.py", module="pkg.mod"):
    return parse_source(textwrap.dedent(src).lstrip("\n"), path, module)


def src_of(text: str) -> str:
    return textwrap.dedent(text).lstrip("\n")


def by_local(parsed):
    return {e.local_qualname: e for e in parsed.entities}


class SplitLinesTests(unittest.TestCase):
    def test_keeps_endings_and_roundtrips(self):
        src = "a = 1\r\nb = 2\rc = 3\nd = 4"
        lines = split_lines(src)
        self.assertEqual(lines, ["a = 1\r\n", "b = 2\r", "c = 3\n", "d = 4"])
        self.assertEqual("".join(lines), src)

    def test_numbering_matches_ast_even_with_form_feed_and_unicode_separators(self):
        src = "x = 1\n\x0c\ny = '\u2028'\ndef f():\n    pass\n"
        lines = split_lines(src)
        self.assertEqual(len(lines), 5)  # str.splitlines() would give 6+
        func = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)][0]
        self.assertEqual(lines[func.lineno - 1], "def f():\n")

    def test_empty(self):
        self.assertEqual(split_lines(""), [])


class ModuleNameTests(unittest.TestCase):
    def test_names(self):
        self.assertEqual(module_name_from_path("pkg/sub/mod.py"), "pkg.sub.mod")
        self.assertEqual(module_name_from_path("pkg/__init__.py"), "pkg")
        self.assertEqual(module_name_from_path("__init__.py"), "")
        self.assertEqual(module_name_from_path("script.py"), "script")
        self.assertEqual(module_name_from_path("src/api/auth.ts", ("src",)), "api.auth")

    def test_source_roots(self):
        self.assertEqual(module_name_from_path("src/pkg/mod.py", ("src",)), "pkg.mod")
        self.assertEqual(module_name_from_path("other/pkg/mod.py", ("src",)), "other.pkg.mod")


class EntityTests(unittest.TestCase):
    def test_functions_classes_methods_and_qualified_names(self):
        p = parse('''
            def top(a, b=1, *args, c: int = 2, **kw) -> bool:
                return True

            class Outer:
                class Inner:
                    def deep(self): ...

                def method(self): ...
        ''')
        e = by_local(p)
        self.assertEqual(set(e), {"top", "Outer", "Outer.Inner", "Outer.Inner.deep", "Outer.method"})
        self.assertEqual(e["top"].kind, EntityKind.FUNCTION)
        self.assertEqual(e["Outer"].kind, EntityKind.CLASS)
        self.assertEqual(e["Outer.Inner"].kind, EntityKind.CLASS)
        self.assertEqual(e["Outer.Inner.deep"].kind, EntityKind.METHOD)
        self.assertEqual(e["Outer.method"].qualified_name, "pkg.mod.Outer.method")
        self.assertEqual(e["Outer.method"].enclosing_class, "pkg.mod.Outer")
        self.assertEqual(e["Outer.Inner"].enclosing_class, "pkg.mod.Outer")
        self.assertIsNone(e["top"].enclosing_class)
        self.assertEqual(e["top"].signature, "def top(a, b=1, *args, c: int=2, **kw) -> bool")

    def test_nested_function_is_distinct_from_enclosing(self):
        p = parse('''
            def outer():
                def inner():
                    return 1
                return inner
        ''')
        e = by_local(p)
        self.assertEqual(e["outer.inner"].parent_entity_id, e["outer"].id)
        self.assertEqual(e["outer.inner"].enclosing_function, "pkg.mod.outer")
        self.assertEqual(e["outer.inner"].kind, EntityKind.FUNCTION)
        self.assertEqual((e["outer"].start_line, e["outer"].end_line), (1, 4))
        self.assertEqual((e["outer.inner"].start_line, e["outer.inner"].end_line), (2, 3))

    def test_decorators_extend_start_line_but_not_def_line(self):
        p = parse('''
            import functools

            @functools.lru_cache(maxsize=None)
            @staticmethod
            async def go(x):
                return x
        ''')
        e = by_local(p)["go"]
        self.assertEqual((e.start_line, e.def_line, e.end_line), (3, 5, 6))
        self.assertEqual(e.decorators, ["functools.lru_cache(maxsize=None)", "staticmethod"])
        self.assertTrue(e.is_async)
        self.assertEqual(e.signature, "async def go(x)")

    def test_docstring_and_range(self):
        p = parse('''
            def f():
                """Summary.

                More text.
                """
                return 1
        ''')
        e = by_local(p)["f"]
        self.assertEqual(e.docstring, "Summary.\n\nMore text.")
        self.assertEqual(e.docstring_range, (2, 5))

    def test_module_docstring(self):
        p = parse('"""Module doc."""\nimport os\n')
        self.assertEqual(p.info.docstring, "Module doc.")
        self.assertEqual(p.info.docstring_range, (1, 1))

    def test_redefinitions_get_distinct_stable_ids(self):
        p = parse('''
            class A:
                @property
                def x(self): return 1

                @x.setter
                def x(self, v): pass
        ''')
        ids = [e.id for e in p.entities if e.name == "x"]
        self.assertEqual(ids, ["pkg/mod.py::A.x", "pkg/mod.py::A.x#2"])

    def test_defs_inside_compound_statements_are_entities_but_not_direct(self):
        p = parse('''
            import sys
            if sys.version_info >= (3,):
                def compat(): return 1
            else:
                def compat(): return 2
        ''')
        compat = [e for e in p.entities if e.name == "compat"]
        self.assertEqual(len(compat), 2)
        self.assertFalse(any(e.direct for e in compat))
        self.assertEqual([s.entity_id for s in p.module_body if s.entity_id], [])

    def test_header_end_multiline_signature_and_docstring(self):
        p = parse('''
            def f(
                a,
                b,
            ) -> int:
                """Doc."""
                x = 1
                return x
        ''')
        e = by_local(p)["f"]
        self.assertEqual(e.header_end_line, 5)
        self.assertEqual([(s.start_line, s.end_line) for s in e.body], [(6, 6), (7, 7)])

    def test_one_liner_is_indivisible(self):
        p = parse("def f(a): return a\n")
        e = by_local(p)["f"]
        self.assertEqual((e.start_line, e.header_end_line, e.end_line), (1, 1, 1))
        self.assertEqual(e.body, [])

    def test_multiline_one_liner_body_absorbed_into_header(self):
        p = parse("def f(a,\n      b): return (a,\n  b)\n")
        e = by_local(p)["f"]
        self.assertEqual(e.header_end_line, e.end_line)

    def test_empty_and_whitespace_files(self):
        for src in ("", "\n\n   \n"):
            p = parse_source(src, "e.py", "e")
            self.assertEqual(p.info.status, "ok")
            self.assertEqual(p.entities, [])


class ImportTests(unittest.TestCase):
    def test_import_forms_and_locations(self):
        p = parse('''
            import os, sys as system
            import a.b.c
            from x.y import z, w as ww
            from . import sibling
            from ..up import thing
            from m import *
        ''')
        imps = p.info.imports
        got = [(i.module, i.name, i.asname, i.level, i.bound_name, i.line) for i in imps]
        self.assertEqual(got, [
            ("os", None, None, 0, "os", 1),
            ("sys", None, "system", 0, "system", 1),
            ("a.b.c", None, None, 0, "a", 2),
            ("x.y", "z", None, 0, "z", 3),
            ("x.y", "w", "ww", 0, "ww", 3),
            (None, "sibling", None, 1, "sibling", 4),
            ("up", "thing", None, 2, "thing", 5),
            ("m", "*", None, 0, None, 6),
        ])
        self.assertTrue(all(i.scope is None and not i.conditional for i in imps))

    def test_scope_and_conditional_flags(self):
        p = parse('''
            try:
                import fast
            except ImportError:
                fast = None

            def f():
                import local
        ''')
        by_mod = {i.module: i for i in p.info.imports}
        self.assertTrue(by_mod["fast"].conditional)
        self.assertIsNone(by_mod["fast"].scope)
        self.assertEqual(by_mod["local"].scope, "pkg/mod.py::f")
        self.assertFalse(by_mod["local"].conditional)


class SyntaxErrorTests(unittest.TestCase):
    def test_syntax_error_is_reported_not_raised(self):
        p = parse_source("def broken(:\n    pass\n", "bad.py", "bad")
        self.assertEqual(p.info.status, "syntax_error")
        self.assertIn("SyntaxError", p.info.error)
        self.assertEqual(p.entities, [])
        self.assertEqual(len(p.lines), 2)

    def test_null_bytes_do_not_crash(self):
        p = parse_source("x = 1\x00\n", "nul.py", "nul")
        self.assertEqual(p.info.status, "syntax_error")

    def test_invalid_escape_warning_is_silenced(self):
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            p = parse_source('x = "\\d"\n', "w.py", "w")
        self.assertEqual(p.info.status, "ok")
        self.assertEqual(caught, [])


class PolyglotLanguageTests(unittest.TestCase):
    def test_language_detection_from_extensions_and_shebangs(self):
        self.assertEqual(detect_language("src/app.ts"), "typescript")
        self.assertEqual(detect_language("src/Comp.tsx"), "typescript")
        self.assertEqual(detect_language("src/index.js"), "javascript")
        self.assertEqual(detect_language("cmd/main.go"), "go")
        self.assertEqual(detect_language("src/lib.rs"), "rust")
        self.assertEqual(detect_language("com/acme/App.java"), "java")
        self.assertEqual(detect_language("src/engine.cpp"), "cpp")
        self.assertEqual(detect_language("Program.cs"), "csharp")
        self.assertEqual(detect_language("app/models/user.rb"), "ruby")
        self.assertEqual(detect_language("src/Auth.php"), "php")
        self.assertEqual(detect_language("schema.sql"), "sql")
        self.assertEqual(detect_language("deploy.sh"), "shell")
        self.assertEqual(detect_language("bin/run", "#!/usr/bin/env node\nconsole.log(1);\n"), "javascript")
        self.assertEqual(detect_language("bin/script", "#!/bin/bash\necho hi\n"), "shell")

    def test_typescript_classes_interfaces_decorators_and_arrow_functions(self):
        source = src_of('''
            import { JwtService } from "./jwt";
            import type { User } from "./models";

            export interface Authenticatable {
                verify(token: string): Promise<User>;
            }

            /**
             * Handles user authentication and token verification.
             */
            @Injectable()
            export class AuthService extends BaseService implements Authenticatable {
                constructor(private readonly jwt: JwtService) {
                    super();
                }

                async verify(token: string): Promise<User> {
                    const payload = this.jwt.decode(token);
                    return this.findUser(payload.sub);
                }
            }

            export const createToken = async (user: User): Promise<string> => {
                return JwtService.sign(user.id);
            };
        ''')
        fi = chunk_source(source, "src/auth.ts")
        assert_partition(self, source, fi)
        self.assertEqual(fi.module.language, "typescript")
        self.assertEqual([i.bound_name for i in fi.module.imports], ["JwtService", "User"])

        ents = {e.id.split("::")[1]: e for e in fi.entities}
        self.assertIn("Authenticatable", ents)
        self.assertEqual(ents["Authenticatable"].kind, EntityKind.INTERFACE)
        self.assertIn("AuthService", ents)
        self.assertEqual(ents["AuthService"].kind, EntityKind.CLASS)
        self.assertEqual(ents["AuthService"].bases, ["BaseService", "Authenticatable"])
        self.assertEqual(ents["AuthService"].decorators, ["Injectable()"])
        self.assertIn("Handles user authentication", ents["AuthService"].docstring or "")

        self.assertIn("AuthService.verify", ents)
        self.assertTrue(ents["AuthService.verify"].is_async)
        self.assertIn("this.jwt.decode", ents["AuthService.verify"].calls)
        self.assertIn("this.findUser", ents["AuthService.verify"].calls)

        self.assertIn("createToken", ents)
        self.assertEqual(ents["createToken"].kind, EntityKind.FUNCTION)
        self.assertTrue(ents["createToken"].is_async)

    def test_go_structs_interfaces_and_receiver_methods(self):
        source = src_of('''
            package server

            import (
                "context"
                "fmt"
                 nethttp "net/http"
            )

            // Store persists session data.
            type Store interface {
                Get(id string) (string, error)
            }

            // Server handles HTTP requests.
            type Server struct {
                addr string
                store Store
            }

            func (s *Server) Start(ctx context.Context) error {
                fmt.Println("starting", s.addr)
                return nethttp.ListenAndServe(s.addr, nil)
            }

            func NewServer(addr string, store Store) *Server {
                return &Server{addr: addr, store: store}
            }
        ''')
        fi = chunk_source(source, "pkg/server.go")
        assert_partition(self, source, fi)
        self.assertEqual(fi.module.language, "go")
        self.assertEqual([i.bound_name for i in fi.module.imports], ["context", "fmt", "nethttp"])

        ents = {e.id.split("::")[1]: e for e in fi.entities}
        self.assertEqual(ents["Store"].kind, EntityKind.INTERFACE)
        self.assertEqual(ents["Server"].kind, EntityKind.STRUCT)
        self.assertEqual(ents["Server.Start"].kind, EntityKind.METHOD)
        self.assertEqual(ents["Server.Start"].enclosing_class, "pkg.server.Server")
        self.assertIn("fmt.Println", ents["Server.Start"].calls)
        self.assertIn("nethttp.ListenAndServe", ents["Server.Start"].calls)
        self.assertEqual(ents["NewServer"].kind, EntityKind.FUNCTION)

    def test_rust_structs_traits_impls_and_functions(self):
        source = src_of('''
            use std::collections::HashMap;
            use crate::metrics::{Counter, Recorder as MetricRecorder};

            /// Key-value cache in memory.
            #[derive(Debug, Clone)]
            pub struct MemoryCache {
                items: HashMap<String, String>,
            }

            pub trait CacheBackend {
                fn get(&self, key: &str) -> Option<String>;
            }

            impl CacheBackend for MemoryCache {
                fn get(&self, key: &str) -> Option<String> {
                    MetricRecorder::record_hit(key);
                    self.items.get(key).cloned()
                }
            }

            pub async fn warm_cache(cache: &MemoryCache) -> usize {
                cache.get("init");
                1
            }
        ''')
        fi = chunk_source(source, "src/cache.rs")
        assert_partition(self, source, fi)
        self.assertEqual(fi.module.language, "rust")
        self.assertEqual([i.bound_name for i in fi.module.imports], ["HashMap", "Counter", "MetricRecorder"])

        ents = {e.id.split("::")[1]: e for e in fi.entities}
        self.assertEqual(ents["MemoryCache"].kind, EntityKind.STRUCT)
        self.assertEqual(ents["CacheBackend"].kind, EntityKind.TRAIT)
        self.assertEqual(ents["MemoryCache#2"].kind, EntityKind.IMPL)
        self.assertEqual(ents["MemoryCache#2"].bases, ["CacheBackend"])
        self.assertEqual(ents["MemoryCache.get"].kind, EntityKind.METHOD)
        self.assertIn("MetricRecorder::record_hit", ents["MemoryCache.get"].calls)
        self.assertTrue(ents["warm_cache"].is_async)

    def test_java_and_cpp_and_csharp_classes_and_methods(self):
        java_src = src_of('''
            package com.example.orders;

            import java.util.List;
            import com.example.db.Database;

            @Service
            public class OrderProcessor extends BaseProcessor implements Runnable {
                private final Database db;

                public OrderProcessor(Database db) {
                    this.db = db;
                }

                @Override
                public void run() {
                    this.db.connect();
                    processPending();
                }
            }
        ''')
        fi_java = chunk_source(java_src, "src/OrderProcessor.java")
        assert_partition(self, java_src, fi_java)
        ents_java = {e.id.split("::")[1]: e for e in fi_java.entities}
        self.assertEqual(ents_java["OrderProcessor"].bases, ["BaseProcessor", "Runnable"])
        self.assertEqual(ents_java["OrderProcessor.OrderProcessor"].kind, EntityKind.CONSTRUCTOR)
        self.assertEqual(ents_java["OrderProcessor.run"].kind, EntityKind.METHOD)
        self.assertIn("this.db.connect", ents_java["OrderProcessor.run"].calls)

        cpp_src = src_of('''
            #include <iostream>
            #include "engine.h"

            class PhysicsEngine : public BaseEngine {
            public:
                void step(double dt) {
                    integrate(dt);
                }
            };

            void PhysicsEngine::reset() {
                clearForces();
            }
        ''')
        fi_cpp = chunk_source(cpp_src, "src/engine.cpp")
        assert_partition(self, cpp_src, fi_cpp)
        ents_cpp = {e.id.split("::")[1]: e for e in fi_cpp.entities}
        self.assertEqual(ents_cpp["PhysicsEngine"].bases, ["BaseEngine"])
        self.assertIn("PhysicsEngine.step", ents_cpp)
        self.assertIn("PhysicsEngine.reset", ents_cpp)

    def test_ruby_sql_and_shell_parsing(self):
        ruby_src = src_of('''
            require "json"
            require_relative "helper"

            class BillingService < ApplicationService
              def charge(user, amount)
                 Helper.validate(amount)
                 JSON.dump({ user: user, amount: amount })
              end
            end
        ''')
        fi_rb = chunk_source(ruby_src, "app/billing.rb")
        assert_partition(self, ruby_src, fi_rb)
        ents_rb = {e.id.split("::")[1]: e for e in fi_rb.entities}
        self.assertEqual(ents_rb["BillingService"].bases, ["ApplicationService"])
        self.assertEqual(ents_rb["BillingService.charge"].kind, EntityKind.METHOD)

        sql_src = src_of('''
            -- Users table definition
            CREATE TABLE users (
                id SERIAL PRIMARY KEY,
                email TEXT NOT NULL UNIQUE
            );

            CREATE OR REPLACE FUNCTION active_user_count() RETURNS INTEGER AS $$
            BEGIN
                RETURN (SELECT COUNT(*) FROM users);
            END;
            $$ LANGUAGE plpgsql;
        ''')
        fi_sql = chunk_source(sql_src, "db/schema.sql")
        assert_partition(self, sql_src, fi_sql)
        ents_sql = {e.id.split("::")[1]: e for e in fi_sql.entities}
        self.assertEqual(ents_sql["users"].kind, EntityKind.STRUCT)
        self.assertEqual(ents_sql["active_user_count"].kind, EntityKind.FUNCTION)

        sh_src = src_of('''
            #!/bin/bash
            set -euo pipefail

            deploy_service() {
                docker_build "$1"
                kubectl_apply "$1"
            }
        ''')
        fi_sh = chunk_source(sh_src, "scripts/deploy.sh")
        assert_partition(self, sh_src, fi_sh)
        ents_sh = {e.id.split("::")[1]: e for e in fi_sh.entities}
        self.assertEqual(ents_sh["deploy_service"].kind, EntityKind.FUNCTION)
        self.assertIn("docker_build", ents_sh["deploy_service"].calls)

    def test_braces_inside_strings_and_comments_never_break_chunking(self):
        source = src_of('''
            export class Parser {
                // Unbalanced brace in comment: {{{
                parse(input: string): string {
                    const fake = "unbalanced } } } { inside string";
                    const tpl = `template { literal } }`;
                    /* block comment with } } } */
                    return fake + tpl + input;
                }
            }
        ''')
        fi = chunk_source(source, "src/parser.ts")
        assert_partition(self, source, fi)
        ents = {e.id.split("::")[1]: e for e in fi.entities}
        self.assertEqual((ents["Parser"].start_line, ents["Parser"].end_line), (1, 9))
        self.assertEqual((ents["Parser.parse"].start_line, ents["Parser.parse"].end_line), (3, 8))


class GraphRagAndEnhancementsTests(unittest.TestCase):
    def test_split_classes_into_methods_option(self):
        source = src_of('''
            class Calculator:
                """Simple calculator."""

                def add(self, a, b):
                    return a + b

                def multiply(self, a, b):
                    return a * b
        ''')
        fi_default = chunk_source(source, "calc.py")
        self.assertEqual(len(fi_default.chunks), 1)
        self.assertEqual(fi_default.chunks[0].chunk_type, ChunkType.CLASS)

        fi_split = chunk_source(source, "calc.py", ChunkerConfig(split_classes_into_methods=True))
        assert_partition(self, source, fi_split)
        self.assertEqual(
            [(c.id, c.chunk_type) for c in fi_split.chunks],
            [
                ("calc.py::Calculator@header.1", ChunkType.HEADER),
                ("calc.py::Calculator.add@whole", ChunkType.METHOD),
                ("calc.py::Calculator.multiply@whole", ChunkType.METHOD),
            ],
        )

    def test_else_and_finally_headers_are_never_left_dangling(self):
        source = src_of('''
            def process(x):
                if x > 0:
                    a = x + 1
                    b = a * 2
                    c = b + 3
                else:
                    a = 0
                    b = 0
                    c = 0
                return c
        ''')
        fi = chunk_source(source, "p.py", ChunkerConfig(max_chunk_size=95))
        assert_partition(self, source, fi)
        for c in fi.chunks:
            last_line = c.text.splitlines()[-1].strip()
            self.assertNotIn(last_line, ("else:", "finally:", "try:"), f"Dangling clause header at end of {c.id}")

    def test_cross_file_polyglot_graph_edges_and_human_readable_outputs(self):
        files = {
            "src/db.ts": src_of('''
                export class Database {
                    query(sql: string): string[] {
                        return [sql];
                    }
                }
            '''),
            "src/user_repo.ts": src_of('''
                import { Database } from "./db";

                export class BaseRepo {
                    log(msg: string): void {}
                }

                export class UserRepo extends BaseRepo {
                    constructor(private db: Database) {
                        super();
                    }

                    findUser(id: string): string[] {
                        this.log(id);
                        return this.db.query("SELECT * FROM users");
                    }
                }
            '''),
            "services/worker.py": src_of('''
                class Worker:
                    def run_job(self, name: str) -> bool:
                        return True
            '''),
        }
        with TempRepo(files) as r:
            idx = index_repository(
                r.root,
                chunker=ChunkerConfig(split_classes_into_methods=True),
            )

        self.assertEqual(len(idx.files), 3)
        self.assertEqual({m.language for m in idx.modules}, {"typescript", "python"})

        inherits_edges = [e for e in idx.edges if e.kind == "inherits" and e.source_id == "src/user_repo.ts::UserRepo"]
        self.assertEqual(len(inherits_edges), 1)
        self.assertEqual(inherits_edges[0].target_id, "src/user_repo.ts::BaseRepo")

        call_edges = [e for e in idx.edges if e.kind == "calls" and e.source_id == "src/user_repo.ts::UserRepo.findUser"]
        call_targets = {e.target_name: e.target_id for e in call_edges}
        self.assertEqual(call_targets["this.log"], "src/user_repo.ts::BaseRepo.log")
        self.assertEqual(call_targets["this.db.query"], "src/db.ts::Database.query")

        tree_str = idx.format_tree()
        self.assertIn("src/user_repo.ts [typescript]", tree_str)
        self.assertIn("UserRepo@header.1", tree_str)

        md_str = idx.to_markdown()
        self.assertIn("# Repository Code Intelligence & Graph RAG Index", md_str)
        self.assertIn("`src/user_repo.ts::UserRepo.findUser`", md_str)

        find_chunk = idx.chunk_map()["src/user_repo.ts::UserRepo.findUser@whole"]
        llm_text = find_chunk.render_for_llm()
        self.assertIn("// File      : src/user_repo.ts", llm_text)
        self.assertIn("// Calls     : this.log, this.db.query", llm_text)
        self.assertIn('return this.db.query("SELECT * FROM users");', llm_text)
        pretty_box = find_chunk.pretty(show_code=True)
        self.assertIn("CHUNK: src/user_repo.ts::UserRepo.findUser@whole", pretty_box)


if __name__ == "__main__":
    unittest.main()
