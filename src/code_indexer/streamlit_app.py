"""Phase 8.2: Streamlit Web Interface (`streamlit_app.py`).

Provides a clean, 3-section Streamlit interface for the Multilingual GraphRAG
Codebase Assistant:
1. **Repository Section**: Select/enter a local repository path, validate & index/synchronize
   it through the existing GraphRAG ingestion pipeline, and inspect live status/metrics.
2. **Question Section**: Choose from 6 suggested example questions or enter a custom
   natural-language question (guarded until a repository is indexed).
3. **Answer & Source Evidence Section**: View the grounded LLM answer alongside expandable
   source-code excerpts (`file_path`, `qualified_name`, `Lstart-Lend`, `origin`, `score`,
   and code excerpt) and classified graph relationships (`[CONFIRMED]` vs `[UNCERTAIN]`).

Can connect either in-process via `GraphRAGWebBackend` (default) or over HTTP to the
FastAPI server when `GRAPHRAG_BACKEND_URL` is set.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List, MutableMapping, Optional, Protocol
import urllib.error
import urllib.request

from .query_understanding import QueryValidationError
from .web_service import (
    DuplicateOperationError,
    GraphRAGWebBackend,
    QueryResponseView,
    RepositoryNotReadyError,
    RepositoryStatusView,
    RepositoryValidationError,
    SUGGESTED_QUESTIONS,
)


class HttpBackendAdapter:
    """Adapter allowing the Streamlit UI to communicate with a remote FastAPI `web_service` instance."""

    def __init__(self, base_url: str, timeout_seconds: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def get_system_status(self) -> Dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/api/status", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get_repository_status(self) -> RepositoryStatusView:
        data = self.get_system_status().get("repository") or {}
        data.pop("is_ready", None)
        return RepositoryStatusView(**data)

    def load_or_sync_repository(
        self,
        repo_path: str,
        *,
        incremental: bool = True,
    ) -> RepositoryStatusView:
        payload = json.dumps({"repo_path": repo_path, "incremental": incremental}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/repository/index",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                r_dict = body.get("repository") or {}
                r_dict.pop("is_ready", None)
                return RepositoryStatusView(**r_dict)
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            detail = raw
            try:
                detail = json.loads(raw).get("detail") or raw
            except Exception:
                pass
            if err.code == 409:
                raise DuplicateOperationError(detail) from err
            if err.code == 400:
                raise RepositoryValidationError(detail) from err
            raise RuntimeError(detail) from err

    def ask_question(self, question: str) -> Dict[str, Any]:
        payload = json.dumps({"question": question}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/query",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            raw = err.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
                if "ok" in parsed:
                    return parsed
                detail = parsed.get("detail") or raw
            except Exception:
                detail = raw
            if err.code == 409:
                raise DuplicateOperationError(detail) from err
            if err.code == 400:
                raise RepositoryNotReadyError(detail) from err
            return {"ok": False, "question": question, "answer": None, "error": detail, "sources": []}

    def configure_llm(
        self,
        *,
        provider: str,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        payload = json.dumps({"provider": provider, "model": model, "base_url": base_url}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/llm/config",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
            return json.loads(resp.read().decode("utf-8")).get("llm", {})

    def clear_conversation(self) -> None:
        req = urllib.request.Request(f"{self.base_url}/api/conversation/clear", data=b"{}", method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_seconds):
            pass


def init_session_state(state: MutableMapping[str, Any], backend: Optional[GraphRAGWebBackend] = None) -> None:
    """Initialize Streamlit `session_state` keys idempotently."""
    if "backend" not in state:
        state["backend"] = backend or GraphRAGWebBackend()
    if "repo_path_input" not in state:
        state["repo_path_input"] = ""
    if "question_input" not in state:
        state["question_input"] = ""
    if "is_busy" not in state:
        state["is_busy"] = False
    if "last_repo_error" not in state:
        state["last_repo_error"] = None
    if "last_query_error" not in state:
        state["last_query_error"] = None
    if "qa_turns" not in state:
        state["qa_turns"] = []


def handle_load_repository_action(state: MutableMapping[str, Any], repo_path: str) -> None:
    """Execute repository validation and indexing/synchronization via the backend."""
    if state.get("is_busy"):
        state["last_repo_error"] = "An operation is already in progress. Please wait."
        return

    state["is_busy"] = True
    state["last_repo_error"] = None
    backend: GraphRAGWebBackend = state["backend"]
    try:
        prev_path = backend.get_repository_status().repo_path
        status = backend.load_or_sync_repository(repo_path, incremental=True)
        state["repo_path_input"] = status.repo_path or repo_path
        if prev_path and prev_path != status.repo_path:
            state["qa_turns"] = []
    except (RepositoryValidationError, DuplicateOperationError, RuntimeError) as exc:
        state["last_repo_error"] = str(exc)
    finally:
        state["is_busy"] = False


def handle_submit_question_action(state: MutableMapping[str, Any], question: str) -> None:
    """Submit a question to the backend while preserving previous conversation on error."""
    if state.get("is_busy"):
        state["last_query_error"] = "A request is already running. Please wait."
        return

    backend: GraphRAGWebBackend = state["backend"]
    repo_status = backend.get_repository_status()
    if not repo_status.is_ready:
        state["last_query_error"] = (
            "Questions cannot be submitted before a repository is loaded and indexed."
        )
        return

    q_clean = (question or "").strip()
    if not q_clean:
        state["last_query_error"] = "Please enter a non-empty question before submitting."
        return

    state["is_busy"] = True
    state["last_query_error"] = None
    try:
        res = backend.ask_question(q_clean)
        res_dict = res.to_dict() if hasattr(res, "to_dict") else dict(res)
        if not res_dict.get("ok"):
            state["last_query_error"] = res_dict.get("error") or "Failed to generate answer."
            # If retrieved sources exist even though LLM failed, still record or surface them without losing history
            if res_dict.get("sources"):
                state["last_failed_sources"] = res_dict["sources"]
        else:
            state["last_failed_sources"] = []
            state["qa_turns"].append(res_dict)
    except (RepositoryNotReadyError, DuplicateOperationError, QueryValidationError, Exception) as exc:
        state["last_query_error"] = str(exc)
    finally:
        state["is_busy"] = False


def render_streamlit_app(
    st_mod: Any = None,
    backend: Optional[GraphRAGWebBackend] = None,
) -> None:
    """Render the complete 3-section Streamlit application."""
    if st_mod is None:
        import streamlit as st_mod  # type: ignore

    st = st_mod
    st.set_page_config(
        page_title="Multilingual GraphRAG Codebase Assistant",
        layout="wide",
    )

    init_session_state(st.session_state, backend=backend)
    active_backend: GraphRAGWebBackend = st.session_state["backend"]
    sys_status = active_backend.get_system_status()
    repo_status = active_backend.get_repository_status()
    llm_info = sys_status.get("llm") or {}
    is_busy = bool(st.session_state.get("is_busy"))

    # Application Title & Brief Description
    st.title("Multilingual GraphRAG Codebase Assistant")
    st.caption(
        "Load a local code repository, index its syntax-aware code chunks and Neo4j property graph, "
        "and ask natural-language questions grounded in retrieved source code."
    )

    if llm_info.get("provider") == "ollama":
        st.info(
            f"**Local Ollama Mode Active:** Model `{llm_info.get('model', 'gemma3:4b')}` "
            f"at `{llm_info.get('base_url', 'http://localhost:11434')}` (no API key required)."
        )
    elif not llm_info.get("configured", False):
        st.warning(
            "LLM API key (`LLM_API_KEY`) is not configured in `.env` or environment variables. "
            "Repository indexing and hybrid source retrieval remain available, but LLM answer "
            "generation requires configuring `LLM_API_KEY` on the backend (or setting `LLM_PROVIDER=ollama` "
            "to run locally via Ollama on your machine)."
        )

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 1: REPOSITORY SELECTION & INDEXING
    # ════════════════════════════════════════════════════════════════════════
    st.header("1. Repository Selection & Indexing")
    repo_input = st.text_input(
        "Local Repository Directory Path",
        value=st.session_state.get("repo_path_input", ""),
        placeholder="/path/to/local/repository",
        disabled=is_busy,
    )
    st.session_state["repo_path_input"] = repo_input

    load_clicked = st.button(
        "Load / Synchronize Repository",
        disabled=is_busy,
        type="primary",
    )
    if load_clicked:
        with st.spinner("Validating and indexing repository..."):
            handle_load_repository_action(st.session_state, repo_input)
        repo_status = active_backend.get_repository_status()

    if st.session_state.get("last_repo_error"):
        st.error(f"Repository Error: {st.session_state['last_repo_error']}")

    if repo_status.status == "unloaded":
        st.info(
            "No repository is currently loaded. Enter a valid local directory path above and click "
            "**Load / Synchronize Repository** to begin."
        )
    elif repo_status.status == "indexing":
        st.info(f"Indexing in progress for `{repo_status.repo_path}`...")
    elif repo_status.status == "ready":
        langs_summary = ", ".join(f"{k} ({v})" for k, v in repo_status.languages.items()) or "none"
        st.success(
            f"**Loaded Repository:** `{repo_status.repo_name}` (`{repo_status.repo_path}`) — "
            f"**{repo_status.files_indexed}** files ({langs_summary}), "
            f"**{repo_status.entities_count}** entities, "
            f"**{repo_status.chunks_count}** chunks, "
            f"**{repo_status.edges_count}** graph edges "
            f"(ingested: {repo_status.files_ingested}, unchanged skipped: {repo_status.files_skipped_unchanged}, "
            f"{repo_status.indexing_duration_ms:.1f} ms)."
        )

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 2: QUESTION INPUT & SUGGESTED QUESTIONS
    # ════════════════════════════════════════════════════════════════════════
    st.header("2. Ask a Question")
    if not repo_status.is_ready:
        st.info("Questions require a successfully indexed repository. Please load a repository in Section 1 first.")

    st.markdown("**Suggested Questions:**")
    cols = st.columns(3)
    for idx, suggestion in enumerate(SUGGESTED_QUESTIONS):
        col = cols[idx % 3]
        if col.button(
            suggestion,
            key=f"suggest_btn_{idx}",
            disabled=(not repo_status.is_ready or is_busy),
        ):
            st.session_state["question_input"] = suggestion

    question_text = st.text_area(
        "Your Question",
        value=st.session_state.get("question_input", ""),
        placeholder="e.g., How does authenticate_request validate bearer tokens?",
        disabled=(not repo_status.is_ready or is_busy),
    )
    st.session_state["question_input"] = question_text

    action_cols = st.columns([1, 1, 1])
    submit_clicked = action_cols[0].button(
        "Submit Question",
        disabled=(not repo_status.is_ready or is_busy),
        type="primary",
    )
    clear_q_clicked = action_cols[1].button("Clear Question", disabled=is_busy)
    clear_conv_clicked = action_cols[2].button("Start New Conversation", disabled=is_busy)

    if clear_q_clicked:
        st.session_state["question_input"] = ""
        st.session_state["last_query_error"] = None

    if clear_conv_clicked:
        st.session_state["question_input"] = ""
        st.session_state["last_query_error"] = None
        st.session_state["qa_turns"] = []
        active_backend.clear_conversation()

    if submit_clicked:
        with st.spinner("Retrieving hybrid graph/lexical/vector evidence and generating answer..."):
            handle_submit_question_action(st.session_state, question_text)

    if st.session_state.get("last_query_error"):
        st.error(f"Query Error: {st.session_state['last_query_error']}")

    # ════════════════════════════════════════════════════════════════════════
    # SECTION 3: ANSWER & EXPANDABLE SOURCE EVIDENCE
    # ════════════════════════════════════════════════════════════════════════
    st.header("3. Answer & Source Evidence")
    qa_turns: List[Dict[str, Any]] = st.session_state.get("qa_turns") or []

    if not qa_turns:
        st.caption(
            "No questions answered in this session yet. Once you submit a question, the grounded "
            "explanation and expandable source-code references will appear here."
        )
        # If the last attempt failed at the LLM step but retrieved sources, still show those sources
        failed_sources = st.session_state.get("last_failed_sources") or []
        if failed_sources:
            st.subheader(f"Retrieved Source Evidence ({len(failed_sources)} chunk(s))")
            _render_source_expanders(st, failed_sources)
    else:
        for turn_idx, turn in enumerate(reversed(qa_turns), start=1):
            st.subheader(f"Q: {turn['question']}")
            if turn.get("insufficient_evidence"):
                st.warning(
                    "Retrieval confidence is low or repository evidence is incomplete for this question."
                )
            st.markdown(turn.get("answer") or "*(No answer text returned)*")

            sources = turn.get("sources") or []
            st.markdown(f"**Supporting Source Evidence ({len(sources)} chunk(s)):**")
            if not sources:
                st.caption("No source-code chunks were returned for this query.")
            else:
                _render_source_expanders(st, sources)

            confirmed = turn.get("confirmed_relationships") or []
            uncertain = turn.get("uncertain_relationships") or []
            if confirmed or uncertain:
                with st.expander(
                    f"Graph Relationships ({len(confirmed)} confirmed, {len(uncertain)} uncertain)"
                ):
                    if confirmed:
                        st.markdown("**Confirmed Static Relationships:**")
                        for ce in confirmed:
                            st.code(ce.get("formatted") or "", language="text")
                    if uncertain:
                        st.markdown("**Uncertain / Unverified Relationships:**")
                        for ue in uncertain:
                            st.code(ue.get("formatted") or "", language="text")


def _render_source_expanders(st: Any, sources: List[Dict[str, Any]]) -> None:
    for idx, src in enumerate(sources, start=1):
        sym = src.get("qualified_name") or src.get("symbol_name") or "<module>"
        label = (
            f"[{idx}] {src.get('file_path')} ({src.get('line_range')}) — "
            f"{sym} [origin={src.get('origin')}, score={src.get('score')}]"
        )
        with st.expander(label):
            st.markdown(
                f"- **File Path:** `{src.get('file_path')}` (`{src.get('line_range')}`)\n"
                f"- **Symbol:** `{sym}` (`{src.get('chunk_type')}`, `{src.get('strategy')}`)\n"
                f"- **Chunk ID:** `{src.get('chunk_id')}`\n"
                + (f"- **Signature:** `{src.get('signature')}`\n" if src.get("signature") else "")
                + f"- **Retrieval Origin & Score:** `{src.get('origin')}` (score=`{src.get('score')}`, RRF=`{src.get('rrf_score')}`)\n"
                + (
                    f"- **Provenance:** {'; '.join(src.get('retrieval_reasons') or [])}"
                    if src.get("retrieval_reasons")
                    else ""
                )
            )
            st.code(src.get("excerpt") or "", language=src.get("language") or "python")


