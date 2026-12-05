"""Comprehensive unit and integration test suite for Phase 8: Web Interface & Backend API (`test_web_interface.py`).

Tests both the FastAPI HTTP endpoints (`create_app`) and the Streamlit UI controller
(`render_streamlit_app`, `handle_load_repository_action`, `handle_submit_question_action`)
using mocked LLM responses, requiring zero real API keys or external Neo4j servers.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from typing import Any, Dict, List, Optional

from fastapi.testclient import TestClient

import _bootstrap  # noqa: F401
from code_indexer.answer_generator import (
    LLMConfig,
    LLMTimeoutError,
    LLMTransportResponse,
)
from code_indexer.streamlit_app import (
    handle_load_repository_action,
    handle_submit_question_action,
    init_session_state,
    render_streamlit_app,
)
from code_indexer.web_service import (
    DuplicateOperationError,
    GraphRAGWebBackend,
    RepositoryNotReadyError,
    RepositoryValidationError,
    SUGGESTED_QUESTIONS,
    create_app,
    validate_repository_path,
)


class MockLLMTransport:
    """Mock LLM transport for deterministic web & UI testing."""

    def __init__(self, responses: List[Any]) -> None:
        self.responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def post_json(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, Any],
        timeout_seconds: float,
    ) -> LLMTransportResponse:
        self.calls.append({"url": url, "headers": dict(headers), "payload": payload})
        idx = min(len(self.calls) - 1, len(self.responses) - 1)
        item = self.responses[idx]
        if isinstance(item, Exception):
            raise item
        return item


def _mock_openai_ok(answer_text: str) -> LLMTransportResponse:
    return LLMTransportResponse(
        status_code=200,
        body=json.dumps(
            {
                "id": "chatcmpl-web-test",
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": answer_text}}],
                "usage": {"prompt_tokens": 180, "completion_tokens": 45, "total_tokens": 225},
            }
        ),
    )


class FakeStreamlitColumn:
    """Lightweight mock column for testing `render_streamlit_app` without a browser."""

    def __init__(self, parent: "FakeStreamlitModule") -> None:
        self.parent = parent

    def button(self, label: str, **kwargs: Any) -> bool:
        return self.parent.button(label, **kwargs)


class FakeStreamlitExpander:
    def __init__(self, parent: "FakeStreamlitModule", label: str) -> None:
        self.parent = parent
        self.label = label

    def __enter__(self) -> "FakeStreamlitExpander":
        self.parent.expanders.append(self.label)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None


class FakeStreamlitSpinner:
    def __enter__(self) -> "FakeStreamlitSpinner":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None


class FakeStreamlitModule:
    """Headless mock of the `streamlit` module to verify UI rendering and widget state."""

    def __init__(
        self,
        *,
        text_inputs: Optional[Dict[str, str]] = None,
        text_areas: Optional[Dict[str, str]] = None,
        clicked_buttons: Optional[List[str]] = None,
    ) -> None:
        self.session_state: Dict[str, Any] = {}
        self._text_inputs = dict(text_inputs or {})
        self._text_areas = dict(text_areas or {})
        self._clicked_buttons = set(clicked_buttons or ())
        self.titles: List[str] = []
        self.headers: List[str] = []
        self.subheaders: List[str] = []
        self.markdowns: List[str] = []
        self.infos: List[str] = []
        self.successes: List[str] = []
        self.warnings: List[str] = []
        self.errors: List[str] = []
        self.codes: List[str] = []
        self.expanders: List[str] = []
        self.buttons_rendered: List[Tuple[str, bool]] = []

    def set_page_config(self, **kwargs: Any) -> None:
        pass

    def title(self, text: str) -> None:
        self.titles.append(text)

    def caption(self, text: str) -> None:
        self.markdowns.append(text)

    def header(self, text: str) -> None:
        self.headers.append(text)

    def subheader(self, text: str) -> None:
        self.subheaders.append(text)

    def markdown(self, text: str) -> None:
        self.markdowns.append(text)

    def info(self, text: str) -> None:
        self.infos.append(text)

    def success(self, text: str) -> None:
        self.successes.append(text)

    def warning(self, text: str) -> None:
        self.warnings.append(text)

    def error(self, text: str) -> None:
        self.errors.append(text)

    def code(self, body: str, language: str = "python") -> None:
        self.codes.append(body)

    def text_input(self, label: str, value: str = "", **kwargs: Any) -> str:
        return self._text_inputs.get(label, value)

    def text_area(self, label: str, value: str = "", **kwargs: Any) -> str:
        return self._text_areas.get(label, value)

    def button(self, label: str, **kwargs: Any) -> bool:
        disabled = bool(kwargs.get("disabled", False))
        self.buttons_rendered.append((label, disabled))
        return (label in self._clicked_buttons) and not disabled

    def columns(self, spec: Any) -> List[FakeStreamlitColumn]:
        n = spec if isinstance(spec, int) else len(spec)
        return [FakeStreamlitColumn(self) for _ in range(n)]

    def expander(self, label: str) -> FakeStreamlitExpander:
        return FakeStreamlitExpander(self, label)

    def spinner(self, text: str) -> FakeStreamlitSpinner:
        return FakeStreamlitSpinner()


_WEB_FIXTURE_FILES: Dict[str, str] = {
    "src/auth/login.py": """def verify_session_token(token: str) -> bool:
    \"\"\"Verify that the user session token has a valid prefix.\"\"\"
    return token.startswith("sess_")

def handle_login_request(raw_token: str) -> bool:
    \"\"\"Authenticate login request by calling verify_session_token.\"\"\"
    if not raw_token:
        return False
    return verify_session_token(raw_token)
""",
    "src/api/router.ts": """export class ApiRouter {
    dispatchRequest(path: string): string {
        return path.trim();
    }
}
""",
}


class WebInterfaceAndBackendTests(unittest.TestCase):
    """Covers all 12 required web frontend and FastAPI backend scenarios."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory()
        cls.repo_root = cls._tmp.name
        for rel, content in _WEB_FIXTURE_FILES.items():
            full = os.path.join(cls.repo_root, *rel.split("/"))
            os.makedirs(os.path.dirname(full), exist_ok=True)
            with open(full, "w", encoding="utf-8") as fh:
                fh.write(content)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _make_configured_backend(self, responses: Optional[List[Any]] = None) -> Tuple[GraphRAGWebBackend, MockLLMTransport]:
        transport = MockLLMTransport(
            responses
            or [
                _mock_openai_ok(
                    "`handle_login_request` (`src/auth/login.py:L5-L9`) validates `raw_token` "
                    "and calls `verify_session_token` (`src/auth/login.py:L1-L3`)."
                )
            ]
        )
        cfg = LLMConfig.from_env(
            env={
                "LLM_PROVIDER": "openai",
                "LLM_API_KEY": "sk-secret-web-test-key-99999",
                "LLM_MODEL": "gpt-4o-mini",
                "LLM_MAX_RETRIES": "1",
                "LLM_RETRY_BASE_DELAY_SECONDS": "0.01",
            }
        )
        backend = GraphRAGWebBackend(llm_config=cfg, llm_transport=transport)
        return backend, transport

    # ── 1. Frontend Starts Successfully (Both Streamlit UI & FastAPI HTML UI) ─

    def test_01_frontend_starts_and_renders_empty_state_successfully(self) -> None:
        """Both the Streamlit UI and FastAPI HTML UI start cleanly and render the 3 sections and empty state."""
        backend, _ = self._make_configured_backend()
        fake_st = FakeStreamlitModule()
        render_streamlit_app(st_mod=fake_st, backend=backend)

        self.assertEqual(fake_st.titles, ["Multilingual GraphRAG Codebase Assistant"])
        self.assertEqual(
            fake_st.headers,
            [
                "1. Repository Selection & Indexing",
                "2. Ask a Question",
                "3. Answer & Source Evidence",
            ],
        )
        # Verify empty state informs user no repository is loaded and Submit Question is disabled
        self.assertTrue(any("No repository is currently loaded" in msg for msg in fake_st.infos))
        self.assertTrue(any("Questions require a successfully indexed repository" in msg for msg in fake_st.infos))
        submit_btn_states = [disabled for label, disabled in fake_st.buttons_rendered if label == "Submit Question"]
        self.assertEqual(submit_btn_states, [True], "Submit Question button must be disabled before repo is loaded")

        # Also verify FastAPI GET / and GET /api/status
        client = TestClient(create_app(backend))
        html_resp = client.get("/")
        self.assertEqual(html_resp.status_code, 200)
        self.assertIn("Multilingual GraphRAG Codebase Assistant", html_resp.text)
        for sq in SUGGESTED_QUESTIONS:
            self.assertIn(sq, html_resp.text)

        status_resp = client.get("/api/status")
        self.assertEqual(status_resp.status_code, 200)
        self.assertEqual(status_resp.json()["repository"]["status"], "unloaded")

    # ── 2. Invalid Repository Paths Are Rejected ─────────────────────────────

    def test_02_invalid_repository_paths_are_rejected(self) -> None:
        """Non-existent paths, regular files, and empty directories without code are rejected with 400 errors."""
        backend, _ = self._make_configured_backend()
        client = TestClient(create_app(backend))

        # Case A: Non-existent path
        r_missing = client.post("/api/repository/index", json={"repo_path": "/non/existent/path/xyz_987"})
        self.assertEqual(r_missing.status_code, 400)
        self.assertIn("does not exist", r_missing.json()["detail"])

        # Case B: File path instead of directory
        file_path = os.path.join(self.repo_root, "src/auth/login.py")
        r_file = client.post("/api/repository/index", json={"repo_path": file_path})
        self.assertEqual(r_file.status_code, 400)
        self.assertIn("not a directory", r_file.json()["detail"])

        # Case C: Empty directory (or directory containing only ignored .git / venv files)
        with tempfile.TemporaryDirectory() as empty_dir:
            os.makedirs(os.path.join(empty_dir, ".git"), exist_ok=True)
            with open(os.path.join(empty_dir, ".git", "config"), "w", encoding="utf-8") as fh:
                fh.write("[core]\n")
            r_empty = client.post("/api/repository/index", json={"repo_path": empty_dir})
            self.assertEqual(r_empty.status_code, 400)
            self.assertIn("No supported source-code files", r_empty.json()["detail"])

    # ── 3. Repository Loading Calls the Existing Backend Pipeline ────────────

    def test_03_repository_loading_invokes_existing_pipeline(self) -> None:
        """Loading a repository runs syntax-aware chunking, Neo4j graph ingestion, BM25F, and vector indexing."""
        backend, _ = self._make_configured_backend()
        fake_st = FakeStreamlitModule(
            text_inputs={"Local Repository Directory Path": self.repo_root},
            clicked_buttons=["Load / Synchronize Repository"],
        )
        render_streamlit_app(st_mod=fake_st, backend=backend)

        status = backend.get_repository_status()
        self.assertTrue(status.is_ready)
        self.assertEqual(status.files_indexed, 2)
        self.assertGreaterEqual(status.entities_count, 3)
        self.assertGreaterEqual(status.chunks_count, 3)
        self.assertGreaterEqual(status.edges_count, 1)
        self.assertIsNotNone(backend.orchestrator)
        self.assertIsNotNone(backend.keyword_retriever)
        self.assertIsNotNone(backend.vector_retriever)
        self.assertTrue(any("Loaded Repository:" in s for s in fake_st.successes))

    # ── 4. Questions Cannot Be Submitted Before a Repository Is Ready ────────

    def test_04_questions_rejected_before_repository_is_ready(self) -> None:
        """Submitting a question before indexing a repository is blocked in both the UI and REST API."""
        backend, _ = self._make_configured_backend()
        client = TestClient(create_app(backend))

        resp = client.post("/api/query", json={"question": "Where is authentication implemented?"})
        self.assertEqual(resp.status_code, 400)
        self.assertIn("No repository is loaded yet", resp.json()["detail"])

        state: Dict[str, Any] = {}
        init_session_state(state, backend=backend)
        handle_submit_question_action(state, "Where is authentication implemented?")
        self.assertIn("before a repository is loaded", state["last_query_error"])
        self.assertEqual(len(state["qa_turns"]), 0)

    # ── 5 & 6. Successful Question Produces Answer & Displays Source References ─

    def test_05_06_successful_question_produces_answer_and_source_references(self) -> None:
        """Submitting a question after indexing returns the LLM answer and renders expandable source excerpts."""
        backend, transport = self._make_configured_backend()
        backend.load_or_sync_repository(self.repo_root)

        fake_st = FakeStreamlitModule(
            text_inputs={"Local Repository Directory Path": self.repo_root},
            text_areas={"Your Question": "How does handle_login_request authenticate a token?"},
            clicked_buttons=["Submit Question"],
        )
        fake_st.session_state["backend"] = backend
        render_streamlit_app(st_mod=fake_st, backend=backend)

        self.assertEqual(len(transport.calls), 1)
        turns = fake_st.session_state["qa_turns"]
        self.assertEqual(len(turns), 1)
        self.assertIn("verify_session_token", turns[0]["answer"])
        self.assertGreater(len(turns[0]["sources"]), 0)

        first_src = turns[0]["sources"][0]
        self.assertEqual(first_src["file_path"], "src/auth/login.py")
        self.assertRegex(first_src["line_range"], r"^L\d+-L\d+$")
        self.assertTrue(first_src["excerpt"])
        self.assertTrue(first_src["origin"])

        # Verify expandable source sections were rendered in Streamlit UI
        self.assertTrue(
            any("src/auth/login.py" in exp for exp in fake_st.expanders),
            f"Expected source expander for src/auth/login.py, got {fake_st.expanders}",
        )
        self.assertGreater(len(fake_st.codes), 0)

    # ── 7. Missing Source References Do Not Crash the Interface ──────────────

    def test_07_missing_source_references_do_not_crash_interface(self) -> None:
        """When a query matches 0 source chunks, both the API and Streamlit UI handle empty sources cleanly."""
        backend, _ = self._make_configured_backend(
            [_mock_openai_ok("The repository does not contain any quantum entanglement modules.")]
        )
        backend.load_or_sync_repository(self.repo_root)
        # Clear retrievers to simulate a query returning 0 source chunks
        assert backend.orchestrator is not None
        backend.orchestrator.keyword_retriever = None
        backend.orchestrator.vector_retriever = None

        fake_st = FakeStreamlitModule(
            text_areas={"Your Question": "Show definition of `non_existent_symbol_xyz_999`"},
            clicked_buttons=["Submit Question"],
        )
        fake_st.session_state["backend"] = backend
        render_streamlit_app(st_mod=fake_st, backend=backend)

        turns = fake_st.session_state["qa_turns"]
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["sources"], [])
        self.assertTrue(turns[0]["insufficient_evidence"])
        self.assertTrue(any("No source-code chunks were returned" in m for m in fake_st.markdowns))

    # ── 8. Backend Errors Displayed Cleanly Without Losing Previous Answers ──

    def test_08_backend_errors_displayed_and_previous_conversation_preserved(self) -> None:
        """If a subsequent question fails (e.g. timeout or 503), the error is shown and prior answers are kept."""
        backend, _ = self._make_configured_backend(
            [
                _mock_openai_ok("First answer: `verify_session_token` checks the `sess_` prefix."),
                LLMTimeoutError("Hosted LLM request timed out after 30.0s."),
                LLMTimeoutError("Hosted LLM request timed out after 30.0s."),
            ]
        )
        backend.load_or_sync_repository(self.repo_root)

        state: Dict[str, Any] = {}
        init_session_state(state, backend=backend)

        # Turn 1 succeeds
        handle_submit_question_action(state, "What does `verify_session_token` do?")
        self.assertIsNone(state["last_query_error"])
        self.assertEqual(len(state["qa_turns"]), 1)

        # Turn 2 times out at the LLM step
        handle_submit_question_action(state, "What happens if `handle_login_request` receives an empty token?")
        self.assertIsNotNone(state["last_query_error"])
        self.assertIn("timed out", state["last_query_error"])
        # Turn 1's answer must still be preserved in state["qa_turns"]!
        self.assertEqual(len(state["qa_turns"]), 1)
        self.assertIn("First answer", state["qa_turns"][0]["answer"])

    # ── 9. Missing LLM Configuration Is Handled Safely ───────────────────────

    def test_09_missing_llm_configuration_handled_safely(self) -> None:
        """When LLM_API_KEY is missing, UI shows a warning, indexing works, and querying returns a clear 503 error + sources."""
        unconfigured_cfg = LLMConfig.from_env(env={"LLM_API_KEY": "your_api_key_here"})
        backend = GraphRAGWebBackend(llm_config=unconfigured_cfg, llm_transport=MockLLMTransport([]))
        client = TestClient(create_app(backend))

        # Status endpoint reports configured=False
        st_resp = client.get("/api/status").json()
        self.assertFalse(st_resp["llm"]["configured"])

        # Indexing succeeds without an LLM key
        idx_resp = client.post("/api/repository/index", json={"repo_path": self.repo_root})
        self.assertEqual(idx_resp.status_code, 200)

        # Querying returns 503 with a clear configuration message AND still includes retrieved sources
        q_resp = client.post("/api/query", json={"question": "What does `verify_session_token` do?"})
        self.assertEqual(q_resp.status_code, 503)
        q_data = q_resp.json()
        self.assertFalse(q_data["ok"])
        self.assertIn("LLM_API_KEY", q_data["error"])
        self.assertGreater(len(q_data["sources"]), 0)

    # ── 10. API Key Is Never Exposed in Frontend Responses or Logs ───────────

    def test_10_api_key_is_never_exposed_in_responses(self) -> None:
        """Secret LLM_API_KEY never appears in /api/status, /api/repository/status, or /api/query responses."""
        secret_key = "sk-secret-web-test-key-99999"
        backend, _ = self._make_configured_backend()
        client = TestClient(create_app(backend))

        client.post("/api/repository/index", json={"repo_path": self.repo_root})
        r1 = client.get("/api/status").text
        r2 = client.get("/api/repository/status").text
        r3 = client.post("/api/query", json={"question": "Explain `handle_login_request`"}).text

        for payload_text in (r1, r2, r3):
            self.assertNotIn(secret_key, payload_text)

    # ── 11. Repeated Questions Reuse Index & Incremental Sync Works ──────────

    def test_11_repeated_questions_do_not_reindex_and_incremental_sync_reuses_state(self) -> None:
        """Asking multiple questions does not re-run indexing; re-synchronizing skips unchanged files."""
        backend, _ = self._make_configured_backend(
            [
                _mock_openai_ok("Answer 1"),
                _mock_openai_ok("Answer 2"),
            ]
        )
        st1 = backend.load_or_sync_repository(self.repo_root)
        self.assertEqual(st1.index_run_count, 1)
        self.assertEqual(st1.files_ingested, 2)
        self.assertEqual(st1.files_skipped_unchanged, 0)

        # Ask two consecutive questions -> index_run_count stays 1
        backend.ask_question("Where is authentication implemented?")
        backend.ask_question("How does `handle_login_request` work?")
        self.assertEqual(backend.get_repository_status().index_run_count, 1)

        # Trigger explicit re-synchronize on the unchanged repository -> all files & vectors skipped as unchanged!
        st2 = backend.load_or_sync_repository(self.repo_root, incremental=True)
        self.assertEqual(st2.index_run_count, 2)
        self.assertEqual(st2.files_skipped_unchanged, 2)
        self.assertEqual(st2.files_ingested, 0)
        self.assertGreaterEqual(st2.vector_chunks_skipped, 3)

    # ── 12. Duplicate Indexing & Concurrent Request Guards ───────────────────

    def test_12_loading_states_and_duplicate_operation_guards(self) -> None:
        """Concurrent indexing or duplicate question submissions while busy are rejected cleanly."""
        backend, _ = self._make_configured_backend()
        backend.load_or_sync_repository(self.repo_root)

        # Simulate an in-flight indexing lock
        backend._index_lock.acquire()
        backend._is_indexing = True
        try:
            with self.assertRaises(DuplicateOperationError):
                backend.load_or_sync_repository(self.repo_root)
            with self.assertRaises(DuplicateOperationError):
                backend.ask_question("What does `verify_session_token` do?")
        finally:
            backend._is_indexing = False
            backend._index_lock.release()

        # Simulate an in-flight query lock
        backend._query_lock.acquire()
        backend._is_querying = True
        try:
            with self.assertRaises(DuplicateOperationError):
                backend.ask_question("Second concurrent question")
        finally:
            backend._is_querying = False
            backend._query_lock.release()



    def test_13_local_ollama_mode_in_web_backend_and_api(self) -> None:
        """Web backend and FastAPI /api/llm/config support switching to local Ollama without an API key."""
        ollama_transport = MockLLMTransport([
            LLMTransportResponse(
                status_code=200,
                body=json.dumps({
                    "model": "qwen2.5-coder:7b",
                    "message": {
                        "role": "assistant",
                        "content": "Local Ollama web answer referencing `src/api/routes.py:L6-L10`.",
                    },
                    "done": True,
                    "prompt_eval_count": 210,
                    "eval_count": 35,
                }),
            )
        ])
        backend = GraphRAGWebBackend(
            llm_config=LLMConfig(provider="openai", model="gpt-4o-mini", api_key=None),
            llm_transport=ollama_transport,
        )
        client = TestClient(create_app(backend))

        # Initially unconfigured because provider is openai with no key
        st0 = client.get("/api/status").json()
        self.assertFalse(st0["llm"]["configured"])

        # Switch to local Ollama via POST /api/llm/config
        cfg_resp = client.post(
            "/api/llm/config",
            json={"provider": "ollama", "model": "qwen2.5-coder:7b", "base_url": "http://localhost:11434"},
        )
        self.assertEqual(cfg_resp.status_code, 200)
        llm_state = cfg_resp.json()["llm"]
        self.assertTrue(llm_state["configured"])
        self.assertTrue(llm_state["is_local_ollama"])
        self.assertEqual(llm_state["api_key_status"], "not_required_local_ollama")

        # Index repository and ask a question using local Ollama without any API key
        client.post("/api/repository/index", json={"repo_path": self.repo_root})
        q_resp = client.post("/api/query", json={"question": "How does handle_checkout_endpoint work?"})
        self.assertEqual(q_resp.status_code, 200)
        q_data = q_resp.json()
        self.assertTrue(q_data["ok"])
        self.assertEqual(q_data["llm_provider"], "ollama")
        self.assertEqual(q_data["llm_model"], "qwen2.5-coder:7b")
        self.assertIn("src/api/routes.py:L6-L10", q_data["answer"])


if __name__ == "__main__":
    unittest.main()
