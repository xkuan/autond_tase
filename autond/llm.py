"""LLM client used by the evolutionary operators.

Supported backends:

- ``codex``: non-interactive Codex CLI using the ChatGPT login in ~/.codex.
  This is the default; inherited codex-xk settings and API credentials are
  excluded from the child process.

- ``anthropic``: real Claude API call via the official ``anthropic``
  Python SDK if installed and the configured API key env var is set.
- ``openai``:   real OpenAI API call.  If the ``openai`` SDK is
  installed it is used; otherwise a stdlib ``urllib`` client falls
  back to a direct ``POST`` against
  ``${api_base_url or 'https://api.openai.com'}/v1/chat/completions``.
  This means the framework can call OpenAI even on machines that lack
  ``pip``.
- ``mock``:    a deterministic, offline backend that produces simple
  textual perturbations of one of the parent candidates.  This lets the
  framework run end-to-end on a workstation without any API access
  (useful for development and CI smoke tests).

The client is intentionally narrow: ``generate(system, user) -> str``.
Higher-level operators wrap it with their own prompt templates.
"""

from __future__ import annotations

import json
import os
import random
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from .config import LLMConfig
from .utils import append_jsonl, ensure_dir, now_iso, sha256_text, slugify


@dataclass
class LLMResponse:
    text: str
    model: str
    provider: str
    elapsed_seconds: float
    raw: dict | None = None


# ---------------------------------------------------------------------------- #
class LLMClient:
    def __init__(self, config: LLMConfig, log_dir: Optional[Path] = None) -> None:
        self.config = config
        self.log_dir = ensure_dir(log_dir) if log_dir is not None else None
        self._anthropic_client = None
        self._openai_client = None
        self._openai_http_api_key: str = ""
        self._openai_http_base_url: str = ""
        self._codex_command: str = ""
        self._provider = self._resolve_provider(config)

    def _resolve_provider(self, cfg: LLMConfig) -> str:
        if cfg.provider == "mock":
            return "mock"
        if cfg.provider == "codex":
            command = shutil.which(cfg.codex_command)
            if command is None:
                raise RuntimeError(
                    f"Codex CLI not found: {cfg.codex_command!r}. Install Codex and "
                    "sign in with ChatGPT, or explicitly select another llm.provider."
                )
            self._codex_command = command
            return "codex"
        if cfg.provider == "anthropic":
            api_key_env = _resolve_api_key_env(cfg.provider, cfg.api_key_env)
            api_key = os.environ.get(api_key_env, "").strip()
            if not api_key:
                if cfg.fallback_to_mock:
                    return "mock"
                raise RuntimeError(
                    f"LLM provider 'anthropic' selected but env var "
                    f"{api_key_env} is not set"
                )
            try:
                import anthropic  # type: ignore
            except ImportError as exc:
                if cfg.fallback_to_mock:
                    return "mock"
                raise RuntimeError(
                    "anthropic SDK not installed. `pip install anthropic` "
                    "or set llm.provider to 'mock'."
                ) from exc
            self._anthropic_client = anthropic.Anthropic(
                api_key=api_key,
                timeout=cfg.request_timeout,
            )
            return "anthropic"
        if cfg.provider == "openai":
            api_key_env = _resolve_api_key_env(cfg.provider, cfg.api_key_env)
            api_key = os.environ.get(api_key_env, "").strip()
            if not api_key:
                if cfg.fallback_to_mock:
                    return "mock"
                raise RuntimeError(
                    f"LLM provider 'openai' selected but env var "
                    f"{api_key_env} is not set"
                )
            # Try the official SDK first; if it is not installed (which
            # is common on minimal Python distributions), fall back to a
            # zero-dependency urllib client.
            try:
                from openai import OpenAI  # type: ignore

                kwargs: dict[str, Any] = {
                    "api_key": api_key,
                    "timeout": cfg.request_timeout,
                }
                if cfg.api_base_url:
                    kwargs["base_url"] = cfg.api_base_url
                if cfg.openai_organization:
                    kwargs["organization"] = cfg.openai_organization
                self._openai_client = OpenAI(**kwargs)
                return "openai"
            except ImportError:
                pass

            self._openai_http_api_key = api_key
            self._openai_http_base_url = (
                cfg.api_base_url.rstrip("/") if cfg.api_base_url else "https://api.openai.com"
            )
            return "openai_http"
        raise ValueError(f"Unknown LLM provider: {cfg.provider}")

    @property
    def provider(self) -> str:
        return self._provider

    # ------------------------------------------------------------------ #
    def generate(self, system: str, user: str, label: str = "call") -> LLMResponse:
        start = time.time()
        max_retries = max(1, self.config.max_retries)
        last_exc: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                if self._provider == "codex":
                    response = self._call_codex(system, user)
                elif self._provider == "anthropic":
                    response = self._call_anthropic(system, user)
                elif self._provider == "openai":
                    response = self._call_openai(system, user)
                elif self._provider == "openai_http":
                    response = self._call_openai_http(system, user)
                else:
                    response = self._call_mock(system, user)
                response.elapsed_seconds = time.time() - start
                if self.config.log_prompts and self.log_dir is not None:
                    self._log(label, system, user, response)
                return response
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < max_retries:
                    time.sleep(self.config.retry_delay)
        raise last_exc  # type: ignore[misc]

    # ------------------------------------------------------------------ #
    def _call_codex(self, system: str, user: str) -> LLMResponse:
        """Use CLI-managed ChatGPT authentication without reading tokens."""
        child_env = os.environ.copy()
        codex_home = Path(self.config.codex_home).expanduser().absolute() if self.config.codex_home else Path.home() / ".codex"
        child_env["CODEX_HOME"] = str(codex_home)
        for key in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "CODEX_ACCESS_TOKEN"):
            child_env.pop(key, None)

        instructions = (
            "Act as a text-generation endpoint. Do not inspect files or invoke tools. "
            "Return the requested response directly as your final message.\n\n" + system
        )
        with tempfile.TemporaryDirectory(prefix="autond-codex-") as workspace:
            output_path = Path(workspace) / "response.txt"
            command = [
                self._codex_command, "exec", "--ignore-user-config", "--ephemeral",
                "--skip-git-repo-check", "--sandbox", "read-only", "--color", "never",
                "--json", "--cd", workspace, "--output-last-message", str(output_path),
                "-c", 'model_provider="openai"',
                "-c", 'forced_login_method="chatgpt"',
                "-c", 'approval_policy="never"',
                "-c", 'web_search="disabled"',
                "-c", 'features.shell_tool=false',
                "-c", "developer_instructions=" + json.dumps(instructions, ensure_ascii=False),
                "-c", "model_reasoning_effort=" + json.dumps(self.config.codex_reasoning_effort),
                "--model", self.config.model, "-",
            ]
            try:
                completed = subprocess.run(
                    command, input=user, capture_output=True, text=True,
                    encoding="utf-8", errors="replace", env=child_env, cwd=workspace,
                    timeout=self.config.codex_timeout,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"Codex generation timed out after {self.config.codex_timeout:g}s") from exc
            events = []
            for line in completed.stdout.splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    events.append(event)
            errors = [e for e in events if e.get("type") in {"error", "turn.failed"}]
            if completed.returncode != 0 or errors:
                detail = json.dumps(errors[-1], ensure_ascii=False) if errors else completed.stderr[-1500:]
                raise RuntimeError(f"Codex generation failed (exit {completed.returncode}): {detail}")
            text = output_path.read_text(encoding="utf-8").strip() if output_path.exists() else ""
            if not text:
                raise RuntimeError("Codex returned no final message; check the ChatGPT login and quota.")
            usage = next((e.get("usage") for e in reversed(events) if e.get("type") == "turn.completed"), None)
            thread_id = next((e.get("thread_id") for e in events if e.get("type") == "thread.started"), None)
            return LLMResponse(
                text=text, model=self.config.model, provider="codex", elapsed_seconds=0.0,
                raw={"thread_id": thread_id, "usage": usage, "codex_home": str(codex_home), "auth_method": "chatgpt"},
            )

    def _call_anthropic(self, system: str, user: str) -> LLMResponse:
        assert self._anthropic_client is not None
        msg = self._anthropic_client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        # Concatenate text-content blocks (the SDK can return multi-block).
        chunks: list[str] = []
        for block in msg.content:
            text = getattr(block, "text", None)
            if text:
                chunks.append(text)
        return LLMResponse(
            text="".join(chunks).strip(),
            model=self.config.model,
            provider="anthropic",
            elapsed_seconds=0.0,
            raw={"id": getattr(msg, "id", None), "stop_reason": getattr(msg, "stop_reason", None)},
        )

    # ------------------------------------------------------------------ #
    def _call_openai(self, system: str, user: str) -> LLMResponse:
        assert self._openai_client is not None
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        _apply_openai_token_limit(kwargs, self.config.max_tokens)
        _apply_openai_temperature(kwargs, self.config.temperature)
        completion = self._openai_client.chat.completions.create(**kwargs)
        text = ""
        if completion.choices:
            text = _coerce_openai_message_content(completion.choices[0].message.content)
        return LLMResponse(
            text=text.strip(),
            model=self.config.model,
            provider="openai",
            elapsed_seconds=0.0,
            raw={
                "id": getattr(completion, "id", None),
                "finish_reason": (
                    getattr(completion.choices[0], "finish_reason", None)
                    if completion.choices
                    else None
                ),
            },
        )

    # ------------------------------------------------------------------ #
    def _call_openai_http(self, system: str, user: str) -> LLMResponse:
        """Zero-dependency OpenAI client using the standard library.

        Used when the official ``openai`` SDK is not installed.  Posts a
        chat-completions request to ``${base_url}/v1/chat/completions``
        with bearer-token auth.
        """
        _ensure_ssl_cert_bundle()
        url = f"{self._openai_http_base_url}/v1/chat/completions"
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        _apply_openai_token_limit(body, self.config.max_tokens)
        _apply_openai_temperature(body, self.config.temperature)
        headers = {
            "Authorization": f"Bearer {self._openai_http_api_key}",
            "Content-Type": "application/json",
        }
        if self.config.openai_organization:
            headers["OpenAI-Organization"] = self.config.openai_organization

        request = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.config.request_timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            err_text = exc.read().decode("utf-8", errors="replace") if hasattr(exc, "read") else str(exc)
            raise RuntimeError(
                f"OpenAI HTTP {exc.code}: {err_text[:500]}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"OpenAI request failed: {exc}") from exc

        choices = payload.get("choices") or []
        text = ""
        finish_reason = None
        if choices:
            first = choices[0]
            message = first.get("message") or {}
            text = _coerce_openai_message_content(message.get("content"))
            finish_reason = first.get("finish_reason")
        return LLMResponse(
            text=text.strip(),
            model=self.config.model,
            provider="openai_http",
            elapsed_seconds=0.0,
            raw={"id": payload.get("id"), "finish_reason": finish_reason},
        )

    # ------------------------------------------------------------------ #
    def _call_mock(self, system: str, user: str) -> LLMResponse:
        """Deterministic offline mock.

        Strategy: extract any ``cpp`` code blocks the user prompt
        included as parents, then return one of them with a tiny textual
        tweak.  This is *not* meant to produce good solvers — it just
        keeps the framework runnable end-to-end without API access.
        """
        if "# Memory Synthesis Goal" in user:
            text = (
                "## Broadly effective changes\n"
                "- Offline mock: no defensible broad change can be inferred.\n\n"
                "## Instance- or regime-specific changes\n"
                "- Offline mock: retain the supplied per-instance evidence for a real model.\n\n"
                "## Ineffective or harmful changes\n"
                "- Offline mock: no defensible harmful change can be inferred.\n\n"
                "## Actionable guidance for future individuals\n"
                "- Preserve validated behavior and make one measurable structural change at a time."
            )
            return LLMResponse(
                text=text,
                model="mock",
                provider="mock",
                elapsed_seconds=0.0,
            )

        parents = _extract_cpp_blocks(user)
        seed_text = sha256_text(system + "\n" + user)
        rng = random.Random(int(seed_text[:12], 16))

        if not parents:
            body = _MOCK_FALLBACK
            if "Problem (JSP)" in system or "Problem (NPFSP)" in system:
                body = body.replace("random_move(sol, state, 2, true)", "random_move(sol, state, 2)")
        else:
            chosen = rng.choice(parents)
            body = _mock_perturb(chosen, rng)

        return LLMResponse(
            text=f"```cpp\n{body}\n```",
            model="mock",
            provider="mock",
            elapsed_seconds=0.0,
        )

    # ------------------------------------------------------------------ #
    def _log(self, label: str, system: str, user: str, response: LLMResponse) -> None:
        if self.log_dir is None:
            return
        record = {
            "ts": now_iso(),
            "label": label,
            "provider": response.provider,
            "model": response.model,
            "elapsed_seconds": response.elapsed_seconds,
            "system_prompt_hash": sha256_text(system)[:16],
            "user_prompt_chars": len(user),
            "response_chars": len(response.text),
            "system_prompt": system,
            "user_prompt": user,
            "response_text": response.text,
            "raw_meta": response.raw,
        }
        append_jsonl(self.log_dir / f"llm_{slugify(label)}.jsonl", record)


# ---------------------------------------------------------------------------- #
_CPP_BLOCK_RE = re.compile(r"```cpp\n(.*?)```", re.DOTALL)
_GENERIC_BLOCK_RE = re.compile(r"```\w*\n(.*?)```", re.DOTALL)


_SSL_BUNDLE_CHECKED = False


def _ensure_ssl_cert_bundle() -> None:
    """Best-effort: point Python at a system CA bundle if it has none.

    Some minimal Python distributions (notably the MSYS2 mingw build on
    Windows) ship without a default CA file, which makes ``urllib``
    connections to ``https://api.openai.com`` fail with
    ``CERTIFICATE_VERIFY_FAILED``.  This helper sets ``SSL_CERT_FILE``
    if it is unset and a well-known bundle is present.  It is a no-op
    on systems that already have a default CA file.
    """
    global _SSL_BUNDLE_CHECKED
    if _SSL_BUNDLE_CHECKED:
        return
    _SSL_BUNDLE_CHECKED = True

    if os.environ.get("SSL_CERT_FILE"):
        return
    try:
        import ssl

        defaults = ssl.get_default_verify_paths()
        if defaults.cafile and Path(defaults.cafile).exists():
            return
    except Exception:
        pass

    candidates = [
        Path(r"C:/msys64/usr/ssl/certs/ca-bundle.crt"),
        Path(r"C:/msys64/mingw64/etc/ssl/cert.pem"),
        Path("/etc/ssl/certs/ca-certificates.crt"),
        Path("/etc/pki/tls/certs/ca-bundle.crt"),
        Path("/etc/ssl/cert.pem"),
    ]
    for cand in candidates:
        if cand.exists():
            os.environ["SSL_CERT_FILE"] = str(cand)
            return


def _openai_uses_completion_tokens(model: str) -> bool:
    """GPT-5+ and o-series models use max_completion_tokens instead of max_tokens."""
    m = model.lower()
    return m.startswith("gpt-5") or m.startswith("o1") or m.startswith("o3") or m.startswith("o4")


def _openai_supports_temperature(model: str) -> bool:
    """o-series reasoning models do not accept a temperature parameter."""
    m = model.lower()
    return not (m.startswith("o1") or m.startswith("o3") or m.startswith("o4"))


def _apply_openai_token_limit(kwargs: dict, max_tokens: int) -> None:
    if _openai_uses_completion_tokens(kwargs.get("model", "")):
        kwargs["max_completion_tokens"] = max_tokens
    else:
        kwargs["max_tokens"] = max_tokens


def _apply_openai_temperature(kwargs: dict, temperature: float) -> None:
    if _openai_supports_temperature(kwargs.get("model", "")):
        kwargs["temperature"] = temperature


def _resolve_api_key_env(provider: str, configured_env: str) -> str:
    configured = configured_env.strip()
    if configured:
        return configured
    defaults = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
    }
    return defaults.get(provider, "OPENAI_API_KEY")


def _coerce_openai_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            text = None
            if isinstance(part, dict):
                text = part.get("text")
            else:
                text = getattr(part, "text", None)
            if text:
                chunks.append(str(text))
        return "".join(chunks)
    return str(content)


def _extract_cpp_blocks(text: str) -> list[str]:
    blocks = _CPP_BLOCK_RE.findall(text)
    if blocks:
        return [b.strip() for b in blocks]
    return [b.strip() for b in _GENERIC_BLOCK_RE.findall(text)]


def extract_function_from_response(response_text: str) -> str | None:
    """Pull a single ``void tabu_search`` definition from a model reply."""
    candidates = _extract_cpp_blocks(response_text)
    if not candidates:
        # Maybe the model returned bare code.
        if "void tabu_search" in response_text:
            candidates = [response_text]

    for cand in candidates:
        extracted = _extract_tabu_function(cand)
        if extracted:
            return extracted
    return None


def _extract_tabu_function(text: str) -> str | None:
    """Extract ``void tabu_search(...) { ... }`` from mixed model output.

    The model may prepend a one-line strategy comment before the
    function body.  We therefore search for the function signature and
    slice exactly one balanced function definition.
    """
    source = text.strip()
    sig_idx = source.find("void tabu_search")
    if sig_idx < 0:
        return None
    source = source[sig_idx:]

    open_idx = source.find("{")
    if open_idx < 0:
        return None

    depth = 0
    in_line_comment = False
    in_block_comment = False
    in_single_quote = False
    in_double_quote = False
    escape = False

    for i, ch in enumerate(source):
        nxt = source[i + 1] if i + 1 < len(source) else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
            continue

        if in_single_quote:
            if ch == "'" and not escape:
                in_single_quote = False
            escape = (ch == "\\") and not escape
            continue

        if in_double_quote:
            if ch == '"' and not escape:
                in_double_quote = False
            escape = (ch == "\\") and not escape
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            continue
        if ch == "'":
            in_single_quote = True
            escape = False
            continue
        if ch == '"':
            in_double_quote = True
            escape = False
            continue

        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return source[: i + 1].strip()

    return None


# ---------------------------------------------------------------------------- #
# Mock-mode utilities
# ---------------------------------------------------------------------------- #


def _mock_perturb(code: str, rng: random.Random) -> str:
    """Apply a tiny textual perturbation to ``code`` (mock LLM only)."""
    options = [
        ("random_move(sol, state, 2)", "random_move(sol, state, 3)"),
        ("random_move(sol, state, 3)", "random_move(sol, state, 2)"),
        ("random_move(sol, state, 2, true)", "random_move(sol, state, 3, true)"),
        ("random_move(sol, state, 3, true)", "random_move(sol, state, 2, true)"),
        ("if (block.length() == 1) continue;", "if (block.length() <= 1) continue;"),
    ]
    rng.shuffle(options)
    for old, new in options:
        if old in code and old != new:
            return code.replace(old, new, 1)
    return code


_MOCK_FALLBACK = """void tabu_search(Solution& sol, const std::vector<Block>& blocks, SearchState& state) {
    random_move(sol, state, 2, true);
}
"""
