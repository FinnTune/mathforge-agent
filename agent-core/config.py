"""Application settings loaded from the process environment.

``python-dotenv`` (called from ``main.async_main``) populates ``os.environ`` from
``.env`` before ``load_settings()`` runs, so the same variable names work locally
and in production.

``Settings`` is immutable (``frozen=True``) so configuration stays stable for the
lifetime of a ``Settings`` instance—handy for tests and clarity.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _default_sandbox_mcp_bin() -> str:
    """Path to the compiled Rust sandbox MCP server, relative to this repo checkout."""
    return str(
        _repo_root() / "mcp-servers" / "sandbox-rs" / "target" / "release" / "mathforge-sandbox-mcp"
    )


def _default_mathkb_mcp_python() -> str:
    """Path to the mathkb server's own venv interpreter, relative to this repo checkout."""
    return str(_repo_root() / "mcp-servers" / "mathkb-py" / ".venv" / "bin" / "python")


def _default_mathkb_mcp_script() -> str:
    return str(_repo_root() / "mcp-servers" / "mathkb-py" / "server.py")


def _default_checkpoint_db_path() -> str:
    return str(Path(__file__).resolve().parent / ".mathforge" / "checkpoints.sqlite3")


def _env_int(key: str, default: int) -> int:
    """Parse ``key`` as int; empty or missing → ``default``."""
    raw = os.getenv(key)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_float(key: str, default: float) -> float:
    """Parse ``key`` as float; empty or missing → ``default``."""
    raw = os.getenv(key)
    if raw is None or raw == "":
        return default
    return float(raw)


@dataclass(frozen=True)
class Settings:
    """Resolved configuration for the chat model, agent graph, and sandbox."""

    llm_provider: str
    llm_api_key: str | None
    llm_base_url: str | None
    model: str
    temperature: float
    max_tokens: int | None
    # LangGraph ``recursion_limit`` — caps agent/tool loop depth (each step counts).
    recursion_limit: int
    # Passed to ``subprocess.run(..., timeout=...)`` in the code sandbox.
    code_timeout_sec: float
    # Working directory for executed code and relative paths like ./plots/.
    workspace_root: str
    log_level: str
    # Rust MCP sandbox server (mcp-servers/sandbox-rs), spawned over stdio.
    sandbox_mcp_bin: str
    # Python interpreter *inside the sandbox process* that has numpy/sympy/
    # matplotlib/scipy installed (see mcp-servers/sandbox-rs/requirements.txt).
    sandbox_python: str
    sandbox_max_memory_mb: int
    sandbox_max_output_bytes: int
    # RAG MCP server (mcp-servers/mathkb-py), spawned over stdio like the sandbox.
    mathkb_mcp_python: str
    mathkb_mcp_script: str
    qdrant_url: str
    qdrant_collection: str
    voyage_api_key: str
    voyage_model: str
    # SQLite-backed LangGraph checkpointer — conversation memory survives a restart.
    checkpoint_db_path: str
    # Cap on planner<->verifier retry loops (safety net against infinite loops).
    verification_max_attempts: int
    # gRPC server bind address (grpc_server.py). Clients use MATHFORGE_GRPC_TARGET
    # directly (see main.py/discord_bot.py) rather than this Settings dataclass.
    grpc_host: str
    grpc_port: int
    # TLS identity for grpc_server.py's listening port. Both unset (the
    # default) means plaintext, matching today's behavior.
    tls_cert_path: str | None
    tls_key_path: str | None
    # OTLP/gRPC endpoint (e.g. "http://jaeger:4317") to export traces to.
    # Unset (default) means tracing is inert — see telemetry.py.
    otlp_endpoint: str | None


def _load_llm_settings() -> tuple[str, str | None, str | None, str]:
    """Resolve provider-neutral LLM configuration, including legacy Anthropic setups."""
    provider = os.getenv("MATHFORGE_LLM_PROVIDER", "").strip().lower()
    if provider == "openai_compatible":
        provider = "openai-compatible"
    if not provider:
        # Existing installations only have ANTHROPIC_API_KEY. Keep those working
        # while making Berget the default for new installations.
        generic_or_berget_key = os.getenv("MATHFORGE_LLM_API_KEY") or os.getenv(
            "BERGET_API_KEY"
        )
        if not generic_or_berget_key and os.getenv("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        elif not generic_or_berget_key and os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        else:
            provider = "berget"

    key_env = {
        "berget": "BERGET_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
    }.get(provider)
    key = os.getenv("MATHFORGE_LLM_API_KEY", "").strip()
    if not key and key_env:
        key = os.getenv(key_env, "").strip()
    if key_env and not key:
        msg = (
            f"{key_env} is not set for LLM provider '{provider}'. Set {key_env} or "
            "MATHFORGE_LLM_API_KEY in .env (see .env.example)."
        )
        raise ValueError(msg)

    base_url = os.getenv("MATHFORGE_LLM_BASE_URL", "").strip()
    if not base_url and provider == "berget":
        base_url = "https://api.berget.ai/v1"
    if provider == "openai-compatible" and not base_url:
        msg = "MATHFORGE_LLM_BASE_URL is required for the 'openai-compatible' provider."
        raise ValueError(msg)

    default_model = {
        "berget": "moonshotai/Kimi-K3.1-Pro",
        "anthropic": "claude-sonnet-4-6",
        "openai": "gpt-4o-mini",
    }.get(provider, "")
    model = os.getenv("MATHFORGE_MODEL", "").strip() or default_model
    if not model:
        msg = f"MATHFORGE_MODEL is required for LLM provider '{provider}'."
        raise ValueError(msg)

    return provider, key or None, base_url or None, model


def load_settings() -> Settings:
    """Read settings from the environment.

    Raises:
        ValueError: If the selected LLM provider is missing required configuration.
    """
    llm_provider, llm_api_key, llm_base_url, model = _load_llm_settings()
    max_tokens_raw = os.getenv("MATHFORGE_MAX_TOKENS", "").strip()
    max_tokens = int(max_tokens_raw) if max_tokens_raw else None

    return Settings(
        llm_provider=llm_provider,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        model=model,
        temperature=_env_float("MATHFORGE_TEMPERATURE", 0.0),
        max_tokens=max_tokens,
        recursion_limit=_env_int("MATHFORGE_RECURSION_LIMIT", 40),
        code_timeout_sec=_env_float("MATHFORGE_CODE_TIMEOUT_SEC", 30.0),
        workspace_root=os.getenv("MATHFORGE_WORKSPACE_ROOT", "."),
        log_level=os.getenv("MATHFORGE_LOG_LEVEL", "INFO").upper(),
        sandbox_mcp_bin=os.getenv("MATHFORGE_SANDBOX_MCP_BIN", _default_sandbox_mcp_bin()),
        sandbox_python=os.getenv("MATHFORGE_SANDBOX_PYTHON", "python3"),
        sandbox_max_memory_mb=_env_int("MATHFORGE_SANDBOX_MAX_MEMORY_MB", 512),
        sandbox_max_output_bytes=_env_int("MATHFORGE_SANDBOX_MAX_OUTPUT_BYTES", 256_000),
        mathkb_mcp_python=os.getenv("MATHFORGE_MATHKB_MCP_PYTHON", _default_mathkb_mcp_python()),
        mathkb_mcp_script=os.getenv("MATHFORGE_MATHKB_MCP_SCRIPT", _default_mathkb_mcp_script()),
        qdrant_url=os.getenv("QDRANT_URL", "http://localhost:6333"),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "mathforge-math-notes"),
        voyage_api_key=os.getenv("VOYAGE_API_KEY", ""),
        voyage_model=os.getenv("VOYAGE_MODEL", "voyage-3-lite"),
        checkpoint_db_path=os.getenv("MATHFORGE_CHECKPOINT_DB_PATH", _default_checkpoint_db_path()),
        verification_max_attempts=_env_int("MATHFORGE_VERIFICATION_MAX_ATTEMPTS", 2),
        grpc_host=os.getenv("MATHFORGE_GRPC_HOST", "127.0.0.1"),
        grpc_port=_env_int("MATHFORGE_GRPC_PORT", 50051),
        tls_cert_path=os.getenv("MATHFORGE_GRPC_TLS_CERT") or None,
        tls_key_path=os.getenv("MATHFORGE_GRPC_TLS_KEY") or None,
        otlp_endpoint=os.getenv("MATHFORGE_OTLP_ENDPOINT") or None,
    )
