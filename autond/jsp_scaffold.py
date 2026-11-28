"""Assemble a JSP GA solver with a frozen legacy or native neighborhood."""

from __future__ import annotations

import re
from pathlib import Path

from .utils import JSP_SOURCE_FILE, patch_source


def build_ga_source(
    neighborhood_code: str,
    *,
    interface: str = "legacy",
    source_file: Path = JSP_SOURCE_FILE,
) -> str:
    """Return self-contained C++ using GA plus strictly improving descent.

    ``legacy`` accepts the existing two- or three-argument ``tabu_search``
    entry point. The runtime adapter collects scored/proposed insertion moves,
    disables tabu, and suppresses perturbation. ``native`` implements the pure
    ``generate_neighbors(const Solution&, const vector<Block>&, vector<Move>&)``
    interface directly. Neither mode runs a tabu-search controller.
    """
    definitions = "#define JSP_DEFAULT_SCAFFOLD_GA 1\n"
    if interface == "legacy":
        match = re.search(r"\bvoid\s+tabu_search\s*\(([^)]*)\)\s*\{", neighborhood_code)
        if match is None:
            raise ValueError("Legacy neighborhood must define void tabu_search(...)")
        parameters = match.group(1)
        if "SearchState" not in parameters:
            if parameters.count(",") != 1:
                raise ValueError("Expected a two- or three-argument tabu_search function")
            # Old helper calls retain their arity through solver overloads.
            neighborhood_code = (
                neighborhood_code[: match.start(1)]
                + parameters + ", SearchState& state"
                + neighborhood_code[match.end(1) :]
            )
    elif interface == "native":
        if not re.search(r"\bvoid\s+generate_neighbors\s*\(", neighborhood_code):
            raise ValueError("Native neighborhood must define void generate_neighbors(...)")
        definitions += "#define JSP_NATIVE_NEIGHBORHOOD 1\n"
    else:
        raise ValueError(f"Unknown JSP neighborhood interface: {interface!r}")
    return definitions + patch_source(neighborhood_code, source_file=source_file)


def resolve_neighborhood(value: str) -> Path:
    """Resolve a seed name, source path, or experiment directory."""
    if value.upper() in {"N5", "N6", "N7", "N8", "VNS"}:
        return JSP_SOURCE_FILE.parent / "seeds" / f"{value.upper()}.cpp"
    path = Path(value).expanduser().resolve()
    if path.is_dir():
        path = path / "final" / "best.cpp"
    if not path.is_file():
        raise FileNotFoundError(f"JSP neighborhood source not found: {path}")
    return path
