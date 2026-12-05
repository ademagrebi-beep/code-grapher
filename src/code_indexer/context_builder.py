"""Deterministic graph-based context selection, ranking, and assembly for LLM answer generation.

Ranks retrieved source snippets using purely structural/graph signals (exact target match,
seed status, relationship alignment, hop distance, file/module constraints, and chunk
completeness), enforces chunk-count and character budgets, and builds a normalized
``QueryContext`` object that keeps raw source-code evidence distinct from graph-derived
relationships and dependency paths.
"""
from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence

from .code_retriever import CodeRetrievalResult, CodeRetriever, RetrievedCodeSnippet
from .graph_retriever import (
    GraphEdgeHit,
    GraphEntityHit,
    GraphModuleHit,
    GraphPathHit,
    GraphRetrievalResult,
    GraphRetriever,
)
from .models import RepositoryIndex
from .neo4j_ingestor import InMemoryGraphDB
from .query_planner import PlannedQuery, QueryPlanner, RetrievalPlan
from .query_understanding import (
    LLMProvider,
    QueryIntent,
    QuerySpec,
    QueryUnderstandingService,
)

logger = logging.getLogger(__name__)


@dataclass
class ContextConfig:
    """Budget and ranking configuration for ``ContextBuilder``."""

    max_chunks: int = 12
    max_context_chars: int = 16000
    include_parent_headers: bool = True
    include_all_seed_chunks: bool = True


@dataclass
class RetrievalMetrics:
    """Latency and exploration telemetry for a single query execution."""

    query_understanding_ms: float = 0.0
    query_planning_ms: float = 0.0
    graph_execution_ms: float = 0.0
    source_retrieval_ms: float = 0.0
    context_assembly_ms: float = 0.0
    total_ms: float = 0.0
    nodes_explored: int = 0
    edges_explored: int = 0
    chunks_retrieved: int = 0
    chunks_selected: int = 0
    chunks_truncated: int = 0
    context_chars: int = 0
    unresolved_references: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in asdict(self).items()
        }


@dataclass
class QueryContext:
    """Normalized, structured evidence package returned to the LLM answer-generation component."""

    question: str
    query_spec: QuerySpec
    target_symbols: List[Dict[str, Any]]
    snippets: List[RetrievedCodeSnippet]
    graph_edges: List[GraphEdgeHit]
    graph_paths: List[GraphPathHit]
    modules: List[GraphModuleHit]
    external_dependencies: List[Dict[str, Any]]
    ambiguous_symbols: List[Dict[str, Any]]
    unresolved_symbols: List[str]
    missing_chunks: List[str]
    stale_references: List[str]
    truncated_chunk_ids: List[str]
    limitations: List[str]
    executed_queries: List[PlannedQuery]
    metrics: RetrievalMetrics

    def to_dict(self) -> Dict[str, Any]:
        return {
            "question": self.question,
            "query_spec": self.query_spec.to_dict(),
            "target_symbols": list(self.target_symbols),
            "snippets": [s.to_dict() for s in self.snippets],
            "graph_edges": [e.to_dict() for e in self.graph_edges],
            "graph_paths": [p.to_dict() for p in self.graph_paths],
            "modules": [m.to_dict() for m in self.modules],
            "external_dependencies": list(self.external_dependencies),
            "ambiguous_symbols": list(self.ambiguous_symbols),
            "unresolved_symbols": list(self.unresolved_symbols),
            "missing_chunks": list(self.missing_chunks),
            "stale_references": list(self.stale_references),
            "truncated_chunk_ids": list(self.truncated_chunk_ids),
            "limitations": list(self.limitations),
            "executed_queries": [q.to_dict() for q in self.executed_queries],
            "metrics": self.metrics.to_dict(),
        }

    def format_for_llm(self) -> str:
        """Render the context into a clearly partitioned prompt for an LLM answer generator.

        Keeps Graph-Derived Structural Evidence explicitly separate from Verified
        Source-Code Snippets and Provenance.
        """
        sections: List[str] = [
            "# Code Intelligence GraphRAG Context",
            f"- **Question**: {self.question}",
            f"- **Interpreted Intent**: `{self.query_spec.intent.value}` "
            f"(direction=`{self.query_spec.direction.value}`, max_depth={self.query_spec.max_depth})",
        ]
        if self.target_symbols:
            t_summary = ", ".join(
                f"`{t['qualified_name']}` ({t['kind']} in `{t['file_path']}:L{t['start_line']}-L{t['end_line']}`)"
                for t in self.target_symbols
            )
            sections.append(f"- **Resolved Target Symbol(s)**: {t_summary}")

        # Section 1: Graph-Derived Structural Evidence (Relationships & Paths)
        sections.append("\n## 1. Graph-Derived Structural Evidence (Relationships & Paths)")
        if not self.graph_edges and not self.graph_paths and not self.modules:
            sections.append("No matching graph relationships or paths were found.")
        else:
            if self.modules:
                sections.append("### Modules / Files")
                for m in self.modules:
                    doc_note = f" — {m.docstring.splitlines()[0]}" if m.docstring else ""
                    sections.append(f"- `{m.file_path}` (`{m.module_name}`, {m.language}, {m.line_count} lines){doc_note}")
            if self.graph_paths:
                sections.append("### Multi-Hop Dependency Paths")
                for p in self.graph_paths:
                    sections.append(f"- ({p.hop_distance} hop{'s' if p.hop_distance != 1 else ''}) `{p.summary}`")
            if self.graph_edges:
                sections.append("### Direct & Transitive Graph Relationships")
                for e in self.graph_edges[:40]:
                    sections.append(f"- [hop {e.hop}] `{e.format_readable()}`")

        # Section 2: Verified Source-Code Snippets (Exact Line Slices & Provenance)
        sections.append("\n## 2. Verified Source-Code Snippets (Exact Repository Slices)")
        if not self.snippets:
            sections.append("No source-code chunks were retrieved.")
        else:
            for idx, s in enumerate(self.snippets, start=1):
                reasons = "; ".join(s.retrieval_reasons) if s.retrieval_reasons else "Graph match"
                sections.append(
                    f"### Snippet {idx}: `{s.chunk_id}` (`{s.file_path}:L{s.start_line}-L{s.end_line}`, "
                    f"score={s.relevance_score:.1f})\n"
                    f"- **Symbol**: `{s.qualified_name or '<module>'}` | **Role**: `{s.chunk_type}` (`{s.strategy}`)\n"
                    f"- **Provenance / Why Retrieved**: {reasons}\n"
                    f"```{s.language}\n{s.text.rstrip()}\n```"
                )

        # Section 3: Ambiguities, Unresolved Targets & Retrieval Limitations
        if (
            self.ambiguous_symbols
            or self.unresolved_symbols
            or self.missing_chunks
            or self.stale_references
            or self.truncated_chunk_ids
            or self.limitations
        ):
            sections.append("\n## 3. Ambiguities, Unresolved References & Limitations")
            if self.unresolved_symbols:
                sections.append(f"- **Unresolved Symbols**: {', '.join(f'`{u}`' for u in self.unresolved_symbols)}")
            if self.ambiguous_symbols:
                cands = ", ".join(
                    f"`{a['qualified_name']}` (`{a['file_path']}:L{a['start_line']}`)"
                    for a in self.ambiguous_symbols
                )
                sections.append(f"- **Ambiguous Symbol Candidates**: {cands}")
            if self.missing_chunks:
                sections.append(f"- **Missing Source Chunks**: {', '.join(f'`{m}`' for m in self.missing_chunks)}")
            if self.stale_references:
                sections.append(f"- **Stale Source References**: {', '.join(self.stale_references)}")
            if self.truncated_chunk_ids:
                sections.append(
                    f"- **Truncated Chunks (Budget Reached)**: {len(self.truncated_chunk_ids)} additional chunk(s) "
                    f"omitted ({', '.join(f'`{c}`' for c in self.truncated_chunk_ids[:5])})"
                )
            for lim in self.limitations:
                sections.append(f"- **Note**: {lim}")

        return "\n".join(sections)

    def pretty(self) -> str:
        """Human-readable summary and formatted context."""
        return self.format_for_llm()


class AnswerGenerator(Protocol):
    """Interface for an existing LLM answer-generation component consuming ``QueryContext``."""

    def generate_answer(self, context: QueryContext) -> str:
        ...


class ContextBuilder:
    """Scores, deduplicates, and budgets retrieved chunks and graph evidence into a ``QueryContext``."""

    def __init__(self, config: Optional[ContextConfig] = None) -> None:
        self.config = config or ContextConfig()

    def build(
        self,
        question: str,
        spec: QuerySpec,
        plan: RetrievalPlan,
        graph_result: GraphRetrievalResult,
        code_result: CodeRetrievalResult,
        understanding_ms: float = 0.0,
        planning_ms: float = 0.0,
    ) -> QueryContext:
        t0 = time.perf_counter()

        # 1. Score every retrieved snippet deterministically using purely graph-derived signals
        for snippet in code_result.snippets:
            snippet.relevance_score = self._score_snippet(snippet, spec, graph_result)

        # 2. Sort snippets by descending relevance_score, then hop distance, then file_path & start_line
        ranked_snippets = sorted(
            code_result.snippets,
            key=lambda s: (-s.relevance_score, s.min_hop_distance, s.file_path, s.start_line),
        )

        # 3. Apply configurable chunk-count and total character budgets
        selected: List[RetrievedCodeSnippet] = []
        truncated_ids: List[str] = []
        used_chars = 0

        for snippet in ranked_snippets:
            snippet_chars = len(snippet.text)
            if len(selected) >= self.config.max_chunks:
                truncated_ids.append(snippet.chunk_id)
                continue
            if selected and (used_chars + snippet_chars > self.config.max_context_chars):
                truncated_ids.append(snippet.chunk_id)
                continue
            selected.append(snippet)
            used_chars += snippet_chars

        # 4. Collect limitations and notes
        limitations: List[str] = list(plan.warnings)
        if spec.is_conceptual_only:
            limitations.append(
                "Semantic/vector code retrieval is not enabled in this graph-only release; "
                "results reflect structural graph overview only."
            )
        if graph_result.errors:
            limitations.extend(graph_result.errors)
        if graph_result.unresolved_targets:
            limitations.append(
                f"Unresolved target symbol(s) not found in the code graph: {', '.join(graph_result.unresolved_targets)}"
            )
        if graph_result.ambiguous_candidates:
            limitations.append(
                f"Symbol '{spec.target_symbol}' matched {len(graph_result.ambiguous_candidates)} definitions across the codebase; "
                "provide a file path or qualified name to narrow to a single symbol."
            )

        assembly_ms = (time.perf_counter() - t0) * 1000.0
        total_ms = (
            understanding_ms
            + planning_ms
            + graph_result.execution_time_ms
            + code_result.retrieval_time_ms
            + assembly_ms
        )

        metrics = RetrievalMetrics(
            query_understanding_ms=understanding_ms,
            query_planning_ms=planning_ms,
            graph_execution_ms=graph_result.execution_time_ms,
            source_retrieval_ms=code_result.retrieval_time_ms,
            context_assembly_ms=assembly_ms,
            total_ms=total_ms,
            nodes_explored=graph_result.nodes_explored,
            edges_explored=graph_result.edges_explored,
            chunks_retrieved=len(code_result.snippets),
            chunks_selected=len(selected),
            chunks_truncated=len(truncated_ids),
            context_chars=used_chars,
            unresolved_references=(
                len(graph_result.unresolved_targets)
                + len(code_result.missing_chunk_ids)
                + len(code_result.stale_references)
            ),
        )

        return QueryContext(
            question=question,
            query_spec=spec,
            target_symbols=[e.to_dict() for e in graph_result.seed_entities],
            snippets=selected,
            graph_edges=graph_result.edges,
            graph_paths=graph_result.paths,
            modules=graph_result.modules,
            external_dependencies=graph_result.external_symbols,
            ambiguous_symbols=[e.to_dict() for e in graph_result.ambiguous_candidates],
            unresolved_symbols=graph_result.unresolved_targets,
            missing_chunks=code_result.missing_chunk_ids,
            stale_references=code_result.stale_references,
            truncated_chunk_ids=truncated_ids,
            limitations=limitations,
            executed_queries=graph_result.executed_queries,
            metrics=metrics,
        )

    def _score_snippet(
        self,
        snippet: RetrievedCodeSnippet,
        spec: QuerySpec,
        graph_result: GraphRetrievalResult,
    ) -> float:
        score = 0.0

        # Signal 1: Seed / starting symbol vs neighbor vs multi-hop
        if snippet.is_seed_chunk:
            # For callers/callees intents, direct 1-hop neighbors and the seed itself are both top priority
            if spec.intent in (QueryIntent.SYMBOL_LOOKUP, QueryIntent.GENERAL_CODE_QUESTION):
                score += 100.0
            else:
                score += 85.0
        elif snippet.min_hop_distance == 1:
            score += 90.0 if spec.intent in (QueryIntent.CALLERS, QueryIntent.CALLEES, QueryIntent.INHERITANCE) else 75.0
        else:
            # Multi-hop distance decay: direct dependencies strictly outrank 2..5 hop dependencies
            score += max(20.0, 75.0 - 15.0 * (snippet.min_hop_distance - 1))

        # Signal 2: Exact symbol name / qualified name match
        if spec.qualified_name and snippet.qualified_name == spec.qualified_name:
            score += 25.0
        elif spec.target_symbol and snippet.qualified_name and snippet.qualified_name.split(".")[-1] == spec.target_symbol:
            score += 15.0

        # Signal 3: File or module constraint match
        if spec.file_constraint and (
            snippet.file_path == spec.file_constraint or snippet.file_path.endswith(spec.file_constraint)
        ):
            score += 20.0

        # Signal 4: Primary / complete entity vs header vs body chunk
        if snippet.is_primary_chunk:
            score += 12.0
        if snippet.strategy == "complete_entity":
            score += 8.0
        elif snippet.chunk_type == "header":
            score += 6.0

        # Signal 5: Standalone syntactic completeness
        if snippet.parses_standalone:
            score += 3.0

        return round(score, 2)


class GraphQueryEngine:
    """End-to-end Graph-Based Query Engine orchestrating understanding, planning, retrieval, and context building."""

    def __init__(
        self,
        memory_db: Optional[InMemoryGraphDB] = None,
        driver: Any = None,
        repository_index: Optional[RepositoryIndex] = None,
        repo_root: Optional[str] = None,
        llm_provider: Optional[LLMProvider] = None,
        answer_generator: Optional[AnswerGenerator] = None,
        context_config: Optional[ContextConfig] = None,
        database: str = "neo4j",
        timeout_seconds: float = 10.0,
    ) -> None:
        known_symbols: List[str] = []
        known_files: List[str] = []
        if repository_index is not None:
            for e in repository_index.entities:
                known_symbols.extend([e.name, e.local_qualname, e.qualified_name])
            for m in repository_index.modules:
                known_files.append(m.file_path)
        elif memory_db is not None:
            for node in memory_db.nodes.values():
                if "Entity" in node.labels:
                    for k in ("name", "local_qualname", "qualified_name"):
                        val = node.properties.get(k)
                        if val:
                            known_symbols.append(val)
                elif "Module" in node.labels:
                    fp = node.properties.get("file_path")
                    if fp:
                        known_files.append(fp)

        self.understanding = QueryUnderstandingService(
            llm_provider=llm_provider,
            known_symbols=known_symbols,
            known_files=known_files,
        )
        self.planner = QueryPlanner()
        self.graph_retriever = GraphRetriever(
            memory_db=memory_db,
            driver=driver,
            database=database,
            timeout_seconds=timeout_seconds,
        )
        self.code_retriever = CodeRetriever(
            repository_index=repository_index,
            memory_db=memory_db,
            driver=driver,
            database=database,
            repo_root=repo_root,
        )
        self.context_builder = ContextBuilder(config=context_config)
        self.answer_generator = answer_generator

    def retrieve(self, question: str, spec_override: Optional[QuerySpec] = None) -> QueryContext:
        """Execute the 9-step graph retrieval flow and return a structured ``QueryContext``."""
        t0 = time.perf_counter()
        if spec_override is not None:
            spec = spec_override
        else:
            spec = self.understanding.understand(question)
        t_understand = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        plan = self.planner.plan(spec)
        t_plan = (time.perf_counter() - t1) * 1000.0

        graph_result = self.graph_retriever.execute_plan(plan)

        if spec.include_source:
            code_result = self.code_retriever.retrieve_chunks(
                graph_result,
                include_all_seed_chunks=self.context_builder.config.include_all_seed_chunks,
                include_parent_headers=self.context_builder.config.include_parent_headers,
            )
        else:
            code_result = CodeRetrievalResult()

        context = self.context_builder.build(
            question=question,
            spec=spec,
            plan=plan,
            graph_result=graph_result,
            code_result=code_result,
            understanding_ms=t_understand,
            planning_ms=t_plan,
        )

        logger.info(
            "GraphQueryEngine intent=%s target=%s nodes=%d edges=%d chunks=%d total_ms=%.2f",
            spec.intent.value,
            spec.qualified_name or spec.target_symbol or spec.file_constraint,
            context.metrics.nodes_explored,
            context.metrics.edges_explored,
            context.metrics.chunks_selected,
            context.metrics.total_ms,
        )
        return context

    def query(self, question: str) -> Dict[str, Any]:
        """Run retrieval and pass the resulting ``QueryContext`` to the configured ``answer_generator`` if present."""
        context = self.retrieve(question)
        answer: Optional[str] = None
        if self.answer_generator is not None:
            answer = self.answer_generator.generate_answer(context)
        return {
            "context": context,
            "formatted_prompt": context.format_for_llm(),
            "answer": answer,
        }
