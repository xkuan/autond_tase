"""Read lower/upper bounds from problem-level ``bks.json`` files."""

from __future__ import annotations

import json
from pathlib import Path

from .utils import BKS_FILE


def load_bounds(file_path: Path = BKS_FILE) -> tuple[dict[str, int], dict[str, int]]:
    """Return ``(lower_bounds, upper_bounds)`` keyed by lowercase instance name.

    Flexible instances may reuse names across variants. Variant-specific keys
    use ``<variant>/<instance>``; bare instance keys are kept only when they are
    unambiguous.
    """
    lower_bounds: dict[str, int] = {}
    upper_bounds: dict[str, int] = {}
    lower_bare_seen: dict[str, int] = {}
    upper_bare_seen: dict[str, int] = {}
    ambiguous_lower: set[str] = set()
    ambiguous_upper: set[str] = set()
    if not file_path or not Path(file_path).exists():
        return lower_bounds, upper_bounds

    rows = json.loads(Path(file_path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        return lower_bounds, upper_bounds

    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("instance", "")).lower().strip()
        variant = str(row.get("variant", "")).lower().strip()
        if not name:
            continue
        keys = [f"{variant}/{name}"] if variant else []
        try:
            value = int(row["lower_bound"])
            for key in keys:
                lower_bounds[key] = value
            if name in lower_bare_seen and lower_bare_seen[name] != value:
                ambiguous_lower.add(name)
                lower_bounds.pop(name, None)
            elif name not in ambiguous_lower:
                lower_bounds[name] = value
                lower_bare_seen[name] = value
        except (KeyError, TypeError, ValueError):
            pass
        try:
            value = int(row["upper_bound"])
            for key in keys:
                upper_bounds[key] = value
            if name in upper_bare_seen and upper_bare_seen[name] != value:
                ambiguous_upper.add(name)
                upper_bounds.pop(name, None)
            elif name not in ambiguous_upper:
                upper_bounds[name] = value
                upper_bare_seen[name] = value
        except (KeyError, TypeError, ValueError):
            pass

    return lower_bounds, upper_bounds


def load_metadata(file_path: Path = BKS_FILE) -> dict[str, dict[str, object]]:
    """Return bks metadata rows keyed like the bounds table."""
    metadata: dict[str, dict[str, object]] = {}
    bare_seen: dict[str, dict[str, object]] = {}
    ambiguous: set[str] = set()
    if not file_path or not Path(file_path).exists():
        return metadata

    rows = json.loads(Path(file_path).read_text(encoding="utf-8"))
    if not isinstance(rows, list):
        return metadata

    for row in rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("instance", "")).lower().strip()
        variant = str(row.get("variant", "")).lower().strip()
        if not name:
            continue
        stored = dict(row)
        if variant:
            metadata[f"{variant}/{name}"] = stored
        if name in bare_seen and bare_seen[name] != stored:
            ambiguous.add(name)
            metadata.pop(name, None)
        elif name not in ambiguous:
            metadata[name] = stored
            bare_seen[name] = stored
    return metadata


def lookup_lower_bound(instance_path: Path, table: dict[str, int]) -> int | None:
    name = instance_path.stem.lower()
    for key in _bound_lookup_keys(instance_path):
        if key in table:
            return table[key]
    if name in table:
        return table[name]
    if "_" in name:
        suffix_name = name.rsplit("_", 1)[-1]
        if suffix_name in table:
            return table[suffix_name]
    return None


def lookup_metadata(instance_path: Path, table: dict[str, dict[str, object]]) -> dict[str, object] | None:
    name = instance_path.stem.lower()
    for key in _bound_lookup_keys(instance_path):
        if key in table:
            return table[key]
    if name in table:
        return table[name]
    if "_" in name:
        suffix_name = name.rsplit("_", 1)[-1]
        if suffix_name in table:
            return table[suffix_name]
    return None


def lookup_size(instance_path: Path, table: dict[str, dict[str, object]]) -> str | None:
    row = lookup_metadata(instance_path, table)
    if not row:
        return None
    size = row.get("size")
    return str(size).strip() if size else None


def _bound_lookup_keys(instance_path: Path) -> list[str]:
    name = instance_path.stem.lower()
    keys: list[str] = []

    parent = instance_path.parent.name.lower()
    if parent:
        keys.append(f"{parent}/{name}")

    if "_" in name:
        variant, suffix_name = name.split("_", 1)
        keys.append(f"{variant}/{suffix_name}")
        keys.append(name)

    keys.extend(_jsp_name_aliases(name))
    keys.append(name)
    return list(dict.fromkeys(keys))


def _jsp_name_aliases(name: str) -> list[str]:
    """Common JSP benchmark filename aliases used by local data files.

    The JSP bks table uses names such as ``abz5`` and ``ta01js``, while
    benchmark files are commonly named ``abz05.txt`` and ``ta01.txt``.
    """
    aliases: list[str] = []
    if len(name) == 5 and name.startswith("abz") and name[3:].isdigit():
        aliases.append(f"abz{int(name[3:])}")
    if len(name) == 4 and name.startswith("ta") and name[2:].isdigit():
        aliases.append(f"{name}js")
    return aliases
