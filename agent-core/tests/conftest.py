"""Pytest fixtures shared across test modules."""

from __future__ import annotations

import pytest

from config import Settings


@pytest.fixture
def dummy_settings(tmp_path) -> Settings:
    """Valid ``Settings`` for building an agent with a fake tool (no MCP server involved)."""
    return Settings(
        llm_provider="berget",
        llm_api_key="test-key-not-used",
        llm_base_url="https://api.berget.ai/v1",
        model="moonshotai/Kimi-K3.1-Pro",
        temperature=0.0,
        max_tokens=None,
        recursion_limit=15,
        code_timeout_sec=5.0,
        workspace_root=str(tmp_path),
        log_level="DEBUG",
        sandbox_mcp_bin="/nonexistent/mathforge-sandbox-mcp",
        sandbox_python="python3",
        sandbox_max_memory_mb=512,
        sandbox_max_output_bytes=256_000,
        mathkb_mcp_python="/nonexistent/mathkb-python",
        mathkb_mcp_script="/nonexistent/server.py",
        qdrant_url="http://localhost:6333",
        qdrant_collection="test-notes",
        voyage_api_key="test-key-not-used",
        voyage_model="voyage-3-lite",
        checkpoint_db_path=str(tmp_path / "checkpoints.sqlite3"),
        verification_max_attempts=2,
        grpc_host="127.0.0.1",
        grpc_port=50051,
        tls_cert_path=None,
        tls_key_path=None,
        otlp_endpoint=None,
    )
