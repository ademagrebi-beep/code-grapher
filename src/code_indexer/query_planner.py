"""Deterministic query planner mapping validated ``QuerySpec`` objects to ``RetrievalPlan`` steps.

Never accepts executable Cypher from user input or the LLM. Every planned step
references a trusted ``TemplateId`` from ``cypher_templates.py`` with bound parameters
and enforced traversal depth (`<= 5`) and result count (`<= 100`) limits.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List

from .cypher_templates import (
    CYPHER_TEMPLATES,
    TemplateId,
    build_bounded_traversal_cypher,
)
from .query_understanding import (
    MAX_RESULT_LIMIT,
    MAX_TRAVERSAL_DEPTH,
    QueryIntent,
    QuerySpec,
    TraversalDirection,
    validate_query_spec,
)


@dataclass(frozen=True)
class PlannedQuery:
    """One approved, parameterized Cypher operation in a ``RetrievalPlan``."""

    template_id: TemplateId
    purpose: str                   # "seed_lookup" | "traversal" | "path_finding" | "overview"
    description: str
    cypher: str
    parameters: Dict[str, Any]
    max_depth: int = 1
    max_results: int = 25

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["template_id"] = self.template_id.value
        return d


@dataclass
class RetrievalPlan:
    """Deterministic sequence of approved graph queries for a ``QuerySpec``."""

    spec: QuerySpec
    steps: List[PlannedQuery] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "spec": self.spec.to_dict(),
            "steps": [s.to_dict() for s in self.steps],
            "warnings": list(self.warnings),
        }


class QueryPlanner:
    """Maps a validated ``QuerySpec`` to an ordered ``RetrievalPlan``."""

    def plan(self, spec: QuerySpec) -> RetrievalPlan:
        """Create a bounded ``RetrievalPlan`` from a ``QuerySpec``."""
        validated = validate_query_spec(spec, original_question=spec.question)
        depth = max(1, min(validated.max_depth, MAX_TRAVERSAL_DEPTH))
        limit = max(1, min(validated.max_results, MAX_RESULT_LIMIT))

        steps: List[PlannedQuery] = []
        warnings: List[str] = list(validated.ambiguity_notes)

        if validated.is_conceptual_only:
            warnings.append(
                "Conceptual query without a specific symbol or file anchor: semantic/vector search is "
                "disabled in this graph-only engine. Returning high-level architectural graph overview."
            )
            steps.append(
                PlannedQuery(
                    template_id=TemplateId.ARCHITECTURE_OVERVIEW,
                    purpose="overview",
                    description="Retrieve repository module and cross-file dependency overview",
                    cypher=CYPHER_TEMPLATES[TemplateId.ARCHITECTURE_OVERVIEW],
                    parameters={"limit": limit},
                    max_depth=1,
                    max_results=limit,
                )
            )
            return RetrievalPlan(spec=validated, steps=steps, warnings=warnings)

        # 1. File / Module Overview intent
        if validated.intent == QueryIntent.FILE_OVERVIEW:
            fp = validated.file_constraint or validated.target_symbol or ""
            steps.append(
                PlannedQuery(
                    template_id=TemplateId.FILE_OVERVIEW,
                    purpose="overview",
                    description=f"Retrieve module metadata and defined entities for '{fp}'",
                    cypher=CYPHER_TEMPLATES[TemplateId.FILE_OVERVIEW],
                    parameters={
                        "file_path": fp,
                        "module_name": validated.module_constraint or validated.qualified_name or fp,
                        "limit": limit,
                    },
                    max_depth=1,
                    max_results=limit,
                )
            )
            steps.append(
                PlannedQuery(
                    template_id=TemplateId.MODULE_IMPORTS_OUTGOING,
                    purpose="traversal",
                    description=f"Retrieve imports declared by '{fp}'",
                    cypher=CYPHER_TEMPLATES[TemplateId.MODULE_IMPORTS_OUTGOING],
                    parameters={
                        "module_id": f"{fp}::<module>",
                        "file_path": fp,
                        "module_name": validated.module_constraint or fp,
                        "limit": limit,
                    },
                    max_depth=1,
                    max_results=limit,
                )
            )
            return RetrievalPlan(spec=validated, steps=steps, warnings=warnings)

        # 2. Architecture Overview intent
        if validated.intent == QueryIntent.ARCHITECTURE:
            steps.append(
                PlannedQuery(
                    template_id=TemplateId.ARCHITECTURE_OVERVIEW,
                    purpose="overview",
                    description="Retrieve modules, top-level definitions, and cross-file dependency bridges",
                    cypher=CYPHER_TEMPLATES[TemplateId.ARCHITECTURE_OVERVIEW],
                    parameters={"limit": limit},
                    max_depth=depth,
                    max_results=limit,
                )
            )
            return RetrievalPlan(spec=validated, steps=steps, warnings=warnings)

        # 3. Imports intent (module-level or symbol-level)
        if validated.intent == QueryIntent.IMPORTS:
            fp = validated.file_constraint or validated.target_symbol or ""
            sym = validated.qualified_name or validated.target_symbol or fp
            if validated.direction == TraversalDirection.INCOMING:
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.MODULE_IMPORTS_INCOMING,
                        purpose="traversal",
                        description=f"Find modules or entities that import '{sym}'",
                        cypher=CYPHER_TEMPLATES[TemplateId.MODULE_IMPORTS_INCOMING],
                        parameters={
                            "target_id": sym,
                            "file_path": fp,
                            "symbol": validated.target_symbol or sym,
                            "limit": limit,
                        },
                        max_depth=1,
                        max_results=limit,
                    )
                )
            else:
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.MODULE_IMPORTS_OUTGOING,
                        purpose="traversal",
                        description=f"Find modules and symbols imported by '{fp or sym}'",
                        cypher=CYPHER_TEMPLATES[TemplateId.MODULE_IMPORTS_OUTGOING],
                        parameters={
                            "module_id": f"{fp}::<module>" if fp else sym,
                            "file_path": fp or sym,
                            "module_name": validated.module_constraint or sym,
                            "limit": limit,
                        },
                        max_depth=1,
                        max_results=limit,
                    )
                )
            return RetrievalPlan(spec=validated, steps=steps, warnings=warnings)

        # 4. Seed symbol resolution step (for symbol_lookup, callers, callees, dependency_trace, inheritance, general)
        if validated.qualified_name:
            steps.append(
                PlannedQuery(
                    template_id=TemplateId.QUALIFIED_SYMBOL_LOOKUP,
                    purpose="seed_lookup",
                    description=f"Resolve qualified symbol '{validated.qualified_name}'",
                    cypher=CYPHER_TEMPLATES[TemplateId.QUALIFIED_SYMBOL_LOOKUP],
                    parameters={
                        "qualified_name": validated.qualified_name,
                        "file_constraint": validated.file_constraint,
                        "kind_filter": validated.entity_kind_filter,
                        "limit": limit,
                    },
                    max_depth=1,
                    max_results=limit,
                )
            )
        elif validated.target_symbol:
            steps.append(
                PlannedQuery(
                    template_id=TemplateId.RESOLVE_CANDIDATE_SYMBOLS,
                    purpose="seed_lookup",
                    description=f"Resolve candidate symbol '{validated.target_symbol}'",
                    cypher=CYPHER_TEMPLATES[TemplateId.RESOLVE_CANDIDATE_SYMBOLS],
                    parameters={
                        "symbol": validated.target_symbol,
                        "qualified_name": validated.qualified_name,
                        "file_constraint": validated.file_constraint,
                        "kind_filter": validated.entity_kind_filter,
                        "limit": limit,
                    },
                    max_depth=1,
                    max_results=limit,
                )
            )

        # If secondary_symbol is present (e.g. path between X and Y), also resolve secondary symbol
        if validated.secondary_symbol:
            steps.append(
                PlannedQuery(
                    template_id=TemplateId.RESOLVE_CANDIDATE_SYMBOLS,
                    purpose="secondary_seed_lookup",
                    description=f"Resolve secondary symbol '{validated.secondary_symbol}'",
                    cypher=CYPHER_TEMPLATES[TemplateId.RESOLVE_CANDIDATE_SYMBOLS],
                    parameters={
                        "symbol": validated.secondary_symbol,
                        "qualified_name": None,
                        "file_constraint": None,
                        "kind_filter": None,
                        "limit": limit,
                    },
                    max_depth=1,
                    max_results=limit,
                )
            )

        # 5. Add intent-specific traversal steps (executed for each resolved seed entity)
        if validated.intent == QueryIntent.SYMBOL_LOOKUP:
            # Also fetch direct callers and callees (1 hop) for rich symbol context
            steps.append(
                PlannedQuery(
                    template_id=TemplateId.FIND_CALLEES,
                    purpose="traversal",
                    description="Fetch direct internal callees of the resolved symbol",
                    cypher=CYPHER_TEMPLATES[TemplateId.FIND_CALLEES],
                    parameters={"target_id": "$SEED_ID", "limit": limit},
                    max_depth=1,
                    max_results=limit,
                )
            )
            steps.append(
                PlannedQuery(
                    template_id=TemplateId.FIND_CALLERS,
                    purpose="traversal",
                    description="Fetch direct callers of the resolved symbol",
                    cypher=CYPHER_TEMPLATES[TemplateId.FIND_CALLERS],
                    parameters={"target_id": "$SEED_ID", "limit": limit},
                    max_depth=1,
                    max_results=limit,
                )
            )

        elif validated.intent == QueryIntent.CALLERS:
            if depth == 1:
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.FIND_CALLERS,
                        purpose="traversal",
                        description="Find direct callers of target symbol",
                        cypher=CYPHER_TEMPLATES[TemplateId.FIND_CALLERS],
                        parameters={"target_id": "$SEED_ID", "limit": limit},
                        max_depth=1,
                        max_results=limit,
                    )
                )
            else:
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.DEPENDENCY_TRACE_INCOMING,
                        purpose="traversal",
                        description=f"Find multi-hop callers up to depth {depth}",
                        cypher=build_bounded_traversal_cypher(TemplateId.DEPENDENCY_TRACE_INCOMING, depth),
                        parameters={"target_id": "$SEED_ID", "limit": limit},
                        max_depth=depth,
                        max_results=limit,
                    )
                )

        elif validated.intent == QueryIntent.CALLEES:
            steps.append(
                PlannedQuery(
                    template_id=TemplateId.FIND_CALLEES,
                    purpose="traversal",
                    description="Find direct internal callees of target symbol",
                    cypher=CYPHER_TEMPLATES[TemplateId.FIND_CALLEES],
                    parameters={"target_id": "$SEED_ID", "limit": limit},
                    max_depth=1,
                    max_results=limit,
                )
            )
            if validated.include_external:
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.FIND_EXTERNAL_CALLEES,
                        purpose="traversal",
                        description="Find external/library callees of target symbol",
                        cypher=CYPHER_TEMPLATES[TemplateId.FIND_EXTERNAL_CALLEES],
                        parameters={"target_id": "$SEED_ID", "limit": limit},
                        max_depth=1,
                        max_results=limit,
                    )
                )
            if depth > 1:
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.DEPENDENCY_TRACE_OUTGOING,
                        purpose="traversal",
                        description=f"Find transitive callees up to depth {depth}",
                        cypher=build_bounded_traversal_cypher(TemplateId.DEPENDENCY_TRACE_OUTGOING, depth),
                        parameters={"target_id": "$SEED_ID", "limit": limit},
                        max_depth=depth,
                        max_results=limit,
                    )
                )

        elif validated.intent == QueryIntent.DEPENDENCY_TRACE:
            if validated.secondary_symbol:
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.SHORTEST_DEPENDENCY_PATHS,
                        purpose="path_finding",
                        description=f"Find dependency path between '{validated.target_symbol}' and '{validated.secondary_symbol}' (max depth {depth})",
                        cypher=build_bounded_traversal_cypher(TemplateId.SHORTEST_DEPENDENCY_PATHS, depth),
                        parameters={"source_id": "$SEED_ID", "target_id": "$SECONDARY_SEED_ID", "limit": limit},
                        max_depth=depth,
                        max_results=limit,
                    )
                )
            if validated.direction in (TraversalDirection.OUTGOING, TraversalDirection.BOTH):
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.DEPENDENCY_TRACE_OUTGOING,
                        purpose="traversal",
                        description=f"Trace outgoing dependencies up to {depth} hops",
                        cypher=build_bounded_traversal_cypher(TemplateId.DEPENDENCY_TRACE_OUTGOING, depth),
                        parameters={"target_id": "$SEED_ID", "limit": limit},
                        max_depth=depth,
                        max_results=limit,
                    )
                )
            if validated.direction in (TraversalDirection.INCOMING, TraversalDirection.BOTH):
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.DEPENDENCY_TRACE_INCOMING,
                        purpose="traversal",
                        description=f"Trace incoming dependents up to {depth} hops",
                        cypher=build_bounded_traversal_cypher(TemplateId.DEPENDENCY_TRACE_INCOMING, depth),
                        parameters={"target_id": "$SEED_ID", "limit": limit},
                        max_depth=depth,
                        max_results=limit,
                    )
                )

        elif validated.intent == QueryIntent.INHERITANCE:
            if validated.direction in (TraversalDirection.OUTGOING, TraversalDirection.BOTH):
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.INHERITANCE_BASES,
                        purpose="traversal",
                        description=f"Traverse base classes / implemented interfaces up to {depth} hops",
                        cypher=build_bounded_traversal_cypher(TemplateId.INHERITANCE_BASES, depth),
                        parameters={"target_id": "$SEED_ID", "limit": limit},
                        max_depth=depth,
                        max_results=limit,
                    )
                )
            if validated.direction in (TraversalDirection.INCOMING, TraversalDirection.BOTH):
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.INHERITANCE_SUBCLASSES,
                        purpose="traversal",
                        description=f"Traverse subclasses / implementors up to {depth} hops",
                        cypher=build_bounded_traversal_cypher(TemplateId.INHERITANCE_SUBCLASSES, depth),
                        parameters={"target_id": "$SEED_ID", "limit": limit},
                        max_depth=depth,
                        max_results=limit,
                    )
                )

        elif validated.intent == QueryIntent.GENERAL_CODE_QUESTION:
            if validated.target_symbol or validated.qualified_name:
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.FIND_CALLEES,
                        purpose="traversal",
                        description="Fetch direct callees for general symbol question",
                        cypher=CYPHER_TEMPLATES[TemplateId.FIND_CALLEES],
                        parameters={"target_id": "$SEED_ID", "limit": limit},
                        max_depth=1,
                        max_results=limit,
                    )
                )
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.FIND_CALLERS,
                        purpose="traversal",
                        description="Fetch direct callers for general symbol question",
                        cypher=CYPHER_TEMPLATES[TemplateId.FIND_CALLERS],
                        parameters={"target_id": "$SEED_ID", "limit": limit},
                        max_depth=1,
                        max_results=limit,
                    )
                )
            elif validated.file_constraint:
                steps.append(
                    PlannedQuery(
                        template_id=TemplateId.FILE_OVERVIEW,
                        purpose="overview",
                        description=f"Overview of file '{validated.file_constraint}'",
                        cypher=CYPHER_TEMPLATES[TemplateId.FILE_OVERVIEW],
                        parameters={
                            "file_path": validated.file_constraint,
                            "module_name": validated.module_constraint or validated.file_constraint,
                            "limit": limit,
                        },
                        max_depth=1,
                        max_results=limit,
                    )
                )

        return RetrievalPlan(spec=validated, steps=steps, warnings=warnings)
