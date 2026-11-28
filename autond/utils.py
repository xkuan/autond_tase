"""Generic utilities used across the framework."""

from __future__ import annotations

import hashlib
import csv
import json
import math
import os
import re
import tempfile
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

BASE_DIR = Path(__file__).resolve().parent.parent
FJSP_SOURCE_FILE = BASE_DIR / "FJSP" / "FJSP.cpp"
JSP_SOURCE_FILE = BASE_DIR / "JSP" / "JSP.cpp"
BENCHMARK_DATA_DIR = BASE_DIR / "benchmark"
SEEDS_DIR = BASE_DIR / "FJSP" / "seeds"
RESULTS_DIR = BASE_DIR / "results"
BKS_FILE = BASE_DIR / "FJSP" / "bks.json"

BEGIN_MARKER = "// ===== BEGIN LLM EDIT REGION ====="
END_MARKER = "// ===== END LLM EDIT REGION ====="


def source_file_for_problem(problem: str) -> Path:
    problem_name = str(problem or "FJSP").upper()
    if problem_name not in {"JSP", "FJSP", "NPFSP"}:
        raise ValueError(f"Unsupported problem: {problem!r}")
    return BASE_DIR / problem_name / f"{problem_name}.cpp"


def read_jsp_source(source_file: Path | None = None) -> str:
    return Path(source_file or FJSP_SOURCE_FILE).read_text(encoding="utf-8")


def split_source(source: str | None = None, *, source_file: Path | None = None) -> tuple[str, str]:
    """Return (front, back) so candidate code can be spliced into the middle."""
    if source is None:
        source = read_jsp_source(source_file)
    if BEGIN_MARKER not in source or END_MARKER not in source:
        label = Path(source_file).name if source_file else "solver source"
        raise RuntimeError(
            f"{label} is missing the LLM edit region markers "
            f"({BEGIN_MARKER!r} / {END_MARKER!r})"
        )
    start = source.index(BEGIN_MARKER)
    end = source.index(END_MARKER) + len(END_MARKER)
    return source[:start], source[end:]


def patch_source(candidate_code: str, source: str | None = None, *, source_file: Path | None = None) -> str:
    """Splice ``candidate_code`` into the LLM edit region of the source."""
    front, back = split_source(source, source_file=source_file)
    return front + candidate_code + back


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def short_hash(text: str, n: int = 16) -> str:
    return sha256_text(text)[:n]


def _to_json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]
    if isinstance(value, set):
        return sorted(_to_json_safe(v) for v in value)
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}
    if is_dataclass(value):
        return _to_json_safe(asdict(value))
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def write_json(path: Path, data: Any) -> None:
    """Atomic JSON write so partial writes never corrupt cache files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_to_json_safe(data), indent=2, ensure_ascii=False)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, record: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(_to_json_safe(record), ensure_ascii=False) + "\n")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_SLUG_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def slugify(text: str) -> str:
    return _SLUG_RE.sub("_", text).strip("_") or "unnamed"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def list_instance_files(directory: Path, pattern: str = "*.fjs") -> list[Path]:
    if not directory.exists():
        return []
    return sorted(directory.glob(pattern))


def detect_testing_dir(problem: str = "FJSP") -> Path:
    return BASE_DIR / str(problem or "FJSP").upper() / "benchmark"


def load_evaluation_instance_files(problem_dir: Path, evaluation_instances_file: Path) -> list[Path]:
    """Load benchmark instances from a compact dataset-instance list."""
    if not evaluation_instances_file.exists():
        return []

    benchmark_root = problem_dir / "benchmark"
    suffix = ".fjs" if problem_dir.name.upper() == "FJSP" else ".txt"
    out: list[Path] = []
    with evaluation_instances_file.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            dataset_instance = (row.get("dataset-instance") or "").strip()
            if not dataset_instance:
                continue
            if "-" in dataset_instance:
                dataset, instance = dataset_instance.split("-", 1)
            else:
                dataset, instance = "", dataset_instance
            candidates = [
                benchmark_root / dataset / f"{instance}{suffix}",
                benchmark_root / "HUdata" / dataset / f"{instance}{suffix}",
                benchmark_root / f"{instance}{suffix}",
            ]
            resolved = next((p for p in candidates if p.exists()), None)
            if resolved is None:
                matches = list(benchmark_root.rglob(f"{instance}{suffix}"))
                resolved = matches[0] if matches else None
            if resolved is None:
                path_value = (row.get("path") or "").strip()
                path_candidate = problem_dir / path_value if path_value else None
                if path_candidate is not None and path_candidate.exists():
                    resolved = path_candidate
            if resolved is None:
                raise FileNotFoundError(
                    f"Cannot resolve evaluation instance {dataset_instance!r} under {benchmark_root}"
                )
            out.append(resolved)
    return sorted(out)


def iter_dataset_instances(root: Path, pattern: str = "*.fjs") -> Iterable[tuple[str, Path]]:
    """Yield ``(group, instance_path)`` for every instance under ``root``."""
    if not root.exists():
        return
    for inst in sorted(root.rglob(pattern)):
        group = str(inst.parent.relative_to(root))
        yield "" if group == "." else group, inst
