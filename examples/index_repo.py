"""Index a polyglot repository, output human-readable trees/Markdown, or ingest into Neo4j (Cypher).

Examples:
    # 1. Human-readable ASCII chunk hierarchy tree
    python examples/index_repo.py /path/to/repo --format tree --split-classes

    # 2. Export a standalone Neo4j .cypher script (for cypher-shell or Neo4j Browser)
    python examples/index_repo.py /path/to/repo --cypher repo_graph.cypher --split-classes

    # 3. Run and verify the full Neo4j ingestion pipeline in-memory
    python examples/index_repo.py /path/to/repo --verify-graph --split-classes

    # 4. Ingest directly into a live Neo4j instance (Bolt / Aura)
    python examples/index_repo.py /path/to/repo --neo4j-uri bolt://localhost:7687 --neo4j-user neo4j --neo4j-password secret
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from code_indexer import (  # noqa: E402
    ChunkerConfig,
    DiscoveryConfig,
    Neo4jConfig,
    Neo4jIngestor,
    build_cypher_plan,
    index_repository,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="Path to the repository root directory")
    ap.add_argument("--max-chunk-size", type=int, default=4000, help="Soft chunk limit in characters (default: 4000)")
    ap.add_argument("--split-classes", action="store_true", help="Always split classes/structs into header + method chunks")
    ap.add_argument("--source-root", action="append", default=[], help="Strip directory prefix from module names (e.g. src)")
    ap.add_argument("--exclude-dir", action="append", default=[], help="Extra directory name to skip")
    ap.add_argument("--exclude-glob", action="append", default=[], help="fnmatch pattern on repo-relative path to skip")
    ap.add_argument(
        "--format",
        choices=("summary", "tree", "pretty", "markdown", "cypher-plan"),
        default="summary",
        help="Human-readable console output format (default: summary)",
    )
    ap.add_argument("--show-code", action="store_true", help="Include numbered source code lines in --format pretty")
    ap.add_argument("--output", help="Write the human-readable report (--format) to this file path")
    ap.add_argument("--jsonl", help="Write one JSON object per chunk to this file")
    ap.add_argument("--cypher", help="Export a standalone Neo4j .cypher script to this file path")
    ap.add_argument("--verify-graph", action="store_true", help="Ingest into the built-in in-memory Neo4j emulator and verify integrity")
    ap.add_argument("--repo-name", default="repository", help="Repository name for Neo4j graph nodes")
    ap.add_argument("--neo4j-uri", help="Live Neo4j Bolt/Aura URI (e.g. bolt://localhost:7687)")
    ap.add_argument("--neo4j-user", default="neo4j", help="Neo4j username (default: neo4j)")
    ap.add_argument("--neo4j-password", help="Neo4j password for live ingestion")
    ap.add_argument("--neo4j-database", default="neo4j", help="Neo4j database name (default: neo4j)")
    args = ap.parse_args()

    index = index_repository(
        args.root,
        DiscoveryConfig(
            source_roots=tuple(args.source_root),
            extra_exclude_dirs=frozenset(args.exclude_dir),
            exclude_globs=tuple(args.exclude_glob),
        ),
        ChunkerConfig(
            max_chunk_size=args.max_chunk_size,
            split_classes_into_methods=args.split_classes,
        ),
    )

    neo_cfg = Neo4jConfig(
        repo_id=f"repo::{args.repo_name}",
        repo_name=args.repo_name,
        database=args.neo4j_database,
    )

    chunks = index.chunks
    if args.format == "tree":
        rendered = index.format_tree()
    elif args.format == "markdown":
        rendered = index.to_markdown()
    elif args.format == "pretty":
        rendered = "\n\n".join(fi.pretty(show_code=args.show_code) for fi in index.files)
    elif args.format == "cypher-plan":
        plan = build_cypher_plan(index, neo_cfg)
        rendered = plan.pretty_summary()
    else:
        langs = dict(collections.Counter(m.language for m in index.modules))
        by_type = dict(collections.Counter(c.chunk_type.value for c in chunks))
        by_strat = dict(collections.Counter(c.metadata.strategy.value for c in chunks))
        by_edge = dict(collections.Counter(e.kind for e in index.edges))
        lines = [
            f"files indexed : {len(index.files)} ({langs})",
            f"entities      : {len(index.entities)}",
            f"chunks        : {len(chunks)}",
            f"graph edges   : {len(index.edges)} ({by_edge})",
            f"by type       : {by_type}",
            f"by strategy   : {by_strat}",
            f"over limit    : {sum(c.metadata.exceeds_limit for c in chunks)} (unsplittable single lines)",
        ]
        for issue in index.issues:
            lines.append(f"issue [{issue.kind}] {issue.file_path}: {issue.message}")
        rendered = "\n".join(lines)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(rendered + "\n")
        print(f"wrote report to {args.output}")
    else:
        print(rendered)

    if args.cypher:
        plan = build_cypher_plan(index, neo_cfg)
        plan.save_cypher_script(args.cypher)
        print(f"wrote Neo4j Cypher script ({len(plan.statements)} statements) to {args.cypher}")

    if args.verify_graph:
        ingestor = Neo4jIngestor.in_memory(neo_cfg)
        res = ingestor.ingest(index)
        print()
        print(res.pretty())
        print(ingestor.memory_db.pretty_report())

    if args.neo4j_uri:
        if not args.neo4j_password:
            raise SystemExit("--neo4j-password is required when --neo4j-uri is specified")
        ingestor = Neo4jIngestor.from_uri(args.neo4j_uri, auth=(args.neo4j_user, args.neo4j_password), config=neo_cfg)
        try:
            res = ingestor.ingest(index, incremental=True)
            print(res.pretty())
        finally:
            ingestor.close()

    if args.jsonl:
        with open(args.jsonl, "w", encoding="utf-8") as fh:
            for c in chunks:
                fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        print(f"wrote {len(chunks)} chunks to {args.jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
