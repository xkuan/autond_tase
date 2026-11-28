"""Helpers to load N5..N8 (and any other) seed candidates from disk."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .candidate import Candidate
from .utils import SEEDS_DIR


def load_seed(name: str, seeds_dir: Path | None = None) -> Candidate:
    seeds_dir = Path(seeds_dir or SEEDS_DIR)
    path = seeds_dir / f"{name}.cpp"
    if not path.exists():
        raise FileNotFoundError(f"Seed {name} not found at {path}")
    code = path.read_text(encoding="utf-8")
    return Candidate(
        code_text=code,
        name=f"seed_{name}",
        origin="seed",
        parents=[],
        generation=0,
        notes=f"loaded from {path}",
    )


def load_seeds(names: Iterable[str], seeds_dir: Path | None = None) -> list[Candidate]:
    return [load_seed(n, seeds_dir) for n in names]


def discover_all_seeds(seeds_dir: Path | None = None) -> list[str]:
    seeds_dir = Path(seeds_dir or SEEDS_DIR)
    if not seeds_dir.exists():
        return []
    return sorted(p.stem for p in seeds_dir.glob("*.cpp"))
