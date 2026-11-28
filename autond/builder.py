"""Cross-platform C++ compilation with caching.

The compiler is auto-detected from PATH.  On Windows we additionally
probe a few well-known MSYS2/MinGW install locations.  The user can
override everything with ``FJSP_CXX`` or ``JSP_CXX`` (compiler binary path).
"""

from __future__ import annotations

import os
import platform
import shutil
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .config import CompilerConfig
from .utils import ensure_dir, sha256_text


def run_solver(
    command: list[str], *, time_limit: int, env: dict[str, str] | None, cwd: Path,
) -> tuple[subprocess.CompletedProcess[str], str | None]:
    """Run a solver with a CPU-time backstop for nonterminating neighborhoods."""
    prlimit = shutil.which("prlimit") if platform.system() == "Linux" else None
    cpu_limit = time_limit + max(25, time_limit // 5)
    if prlimit:
        # The normal cutoff is in the solver. The OS limit also applies if a
        # generated neighborhood never returns, without penalizing CPU contention.
        command = [prlimit, f"--cpu={cpu_limit}:{cpu_limit + 1}", "--", *command]
    result = subprocess.run(command, env=env, cwd=cwd, capture_output=True, text=True, errors="replace")
    timeout = None
    if prlimit and result.returncode == -signal.SIGXCPU:
        timeout = f"Solver exceeded {cpu_limit}s of CPU time (requested budget: {time_limit}s)."
    return result, timeout


@dataclass
class CompileResult:
    ok: bool
    binary_path: Path | None
    stdout: str
    stderr: str
    compiler_command: list[str]


class Builder:
    """Compile candidate C++ source with caching by code hash + flags."""

    def __init__(self, config: CompilerConfig, build_dir: Path) -> None:
        self.config = config
        # Always work with absolute paths so the compile cwd cannot
        # accidentally double-up the build directory in source paths.
        self.build_dir = ensure_dir(Path(build_dir).resolve())
        self._compiler = self._discover_compiler(config.cxx)
        self._suffix = ".exe" if platform.system() == "Windows" else ""
        self._env = self._build_env()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _discover_compiler(preferred: str) -> str:
        env_override = os.environ.get("FJSP_CXX") or os.environ.get("JSP_CXX")
        if env_override:
            return env_override

        if Path(preferred).is_absolute() and Path(preferred).exists():
            return preferred

        # PATH lookup
        found = shutil.which(preferred)
        if found:
            return found

        if platform.system() == "Windows":
            for candidate in (
                r"C:\msys64\mingw64\bin\g++.exe",
                r"C:\msys64\ucrt64\bin\g++.exe",
                r"C:\msys64\clang64\bin\clang++.exe",
                r"C:\MinGW\bin\g++.exe",
            ):
                if Path(candidate).exists():
                    return candidate

        # Last resort: also try clang++
        for fallback in ("g++", "clang++", "c++"):
            found = shutil.which(fallback)
            if found:
                return found

        raise RuntimeError(
            "Could not locate a C++ compiler.  Set FJSP_CXX or install g++/clang++."
        )

    def _build_env(self) -> dict[str, str]:
        env = os.environ.copy()
        # On Windows, ensure the compiler's directory is on PATH so
        # cc1plus / runtime DLLs are reachable.
        if platform.system() == "Windows":
            comp_dir = str(Path(self._compiler).parent)
            env["PATH"] = comp_dir + os.pathsep + env.get("PATH", "")
        return env

    # ------------------------------------------------------------------ #
    @property
    def compiler_id(self) -> str:
        return f"{Path(self._compiler).name}|{self.config.optimization}|-std={self.config.std}|{','.join(self.config.extra_flags)}"

    @property
    def binary_suffix(self) -> str:
        return self._suffix

    # ------------------------------------------------------------------ #
    def cached_binary_path(self, code_hash: str) -> Path:
        return self.build_dir / f"{code_hash}{self._suffix}"

    def compile_text(self, code_text: str) -> CompileResult:
        """Compile a *full* C++ source string.  Caches by sha256."""
        text_hash = sha256_text(code_text + "|" + self.compiler_id)
        binary_path = self.cached_binary_path(text_hash)
        src_path = self.build_dir / f"{text_hash}.cpp"

        if binary_path.exists():
            return CompileResult(
                ok=True,
                binary_path=binary_path,
                stdout="",
                stderr="(cached)",
                compiler_command=[],
            )

        src_path.write_text(code_text, encoding="utf-8")
        return self._invoke(src_path, binary_path)

    def _invoke(self, src_path: Path, binary_path: Path) -> CompileResult:
        cmd: Sequence[str] = [
            self._compiler,
            str(src_path),
            self.config.optimization,
            f"-std={self.config.std}",
            *self.config.extra_flags,
            "-o",
            str(binary_path),
        ]
        try:
            proc = subprocess.run(
                cmd,
                env=self._env,
                cwd=str(self.build_dir),
                capture_output=True,
                text=True,
                timeout=self.config.timeout_seconds,
                errors="replace",
            )
        except subprocess.TimeoutExpired as exc:
            return CompileResult(
                ok=False,
                binary_path=None,
                stdout=exc.stdout or "",
                stderr=f"Compile timed out after {self.config.timeout_seconds}s",
                compiler_command=list(cmd),
            )
        except FileNotFoundError as exc:
            return CompileResult(
                ok=False,
                binary_path=None,
                stdout="",
                stderr=f"Compiler not found: {exc}",
                compiler_command=list(cmd),
            )

        if proc.returncode != 0 or not binary_path.exists():
            # Some MinGW builds intermittently swallow stderr - retry once
            # with file redirection so we can give a useful error.
            if not proc.stderr:
                proc = self._invoke_with_file_redirect(src_path, binary_path, list(cmd))
            return CompileResult(
                ok=False,
                binary_path=None,
                stdout=proc.stdout or "",
                stderr=proc.stderr or f"compile failed (rc={proc.returncode})",
                compiler_command=list(cmd),
            )

        return CompileResult(
            ok=True,
            binary_path=binary_path,
            stdout=proc.stdout,
            stderr=proc.stderr,
            compiler_command=list(cmd),
        )

    def _invoke_with_file_redirect(
        self, src_path: Path, binary_path: Path, cmd: list[str]
    ) -> subprocess.CompletedProcess:
        out_path = src_path.with_suffix(".stdout.log")
        err_path = src_path.with_suffix(".stderr.log")
        with out_path.open("w", encoding="utf-8") as out_fh, err_path.open(
            "w", encoding="utf-8"
        ) as err_fh:
            rc = subprocess.call(
                cmd,
                env=self._env,
                cwd=str(self.build_dir),
                stdout=out_fh,
                stderr=err_fh,
            )
        out_text = out_path.read_text(encoding="utf-8", errors="replace")
        err_text = err_path.read_text(encoding="utf-8", errors="replace")
        try:
            out_path.unlink()
            err_path.unlink()
        except FileNotFoundError:
            pass
        return subprocess.CompletedProcess(cmd, rc, out_text, err_text)

    # ------------------------------------------------------------------ #
    def env_for_run(self) -> dict[str, str]:
        return dict(self._env)
