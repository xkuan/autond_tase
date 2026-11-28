"""Gap-vector diversity and instance-champion survival utilities."""

from __future__ import annotations

from typing import Sequence

from .candidate import Candidate


def _gap_vector(candidate: Candidate) -> tuple[tuple[str, float], ...]:
    """Return the quick-evaluation gap vector ordered by instance name."""
    ev = candidate.quick_eval
    if ev is None or not ev.instance_results:
        return ()

    values: list[tuple[str, float]] = []
    for result in ev.instance_results:
        gap = result.gap_pct
        if gap is None:
            return ()
        values.append((result.instance, float(gap)))
    values.sort(key=lambda item: item[0])
    return tuple(values)


def gap_vector_l1_distance(a: Candidate, b: Candidate) -> float:
    """Return the L1 distance between aligned per-instance gap vectors.

    A missing or mismatched vector has distance zero, so incomplete
    evaluations cannot be rewarded as artificially diverse.
    """
    va = _gap_vector(a)
    vb = _gap_vector(b)
    if not va or len(va) != len(vb):
        return 0.0
    if any(name_a != name_b for (name_a, _), (name_b, _) in zip(va, vb)):
        return 0.0
    return sum(abs(gap_a - gap_b) for (_, gap_a), (_, gap_b) in zip(va, vb))


def instance_champion_limit(target_size: int, elite_size: int) -> int:
    """Return the shared cap for protected or analysis-evidence champions."""
    elite_n = min(max(0, elite_size), max(0, target_size))
    return max(0, (max(0, target_size) - elite_n) // 2)


def select_instance_champions(
    candidates: Sequence[Candidate],
    exclude_hashes: set[str] | None = None,
    limit: int | None = None,
) -> list[Candidate]:
    """Select true instance champions with one shared ranking definition.

    Instance winners are determined over the complete candidate pool by
    makespan, then iterations. Exclusions are applied only after the winners
    are known, so an elite winner never promotes its runner-up. Candidates are
    ranked by champion count descending and quick-evaluation fitness ascending.
    """
    excluded = exclude_hashes or set()
    best_per_instance: dict[str, tuple[float, float, Candidate]] = {}

    # Determine the real winner on each instance across the full pool. Elites
    # are filtered only after winner counts are known; otherwise the runner-up
    # to an elite would be incorrectly promoted as an instance champion.
    for candidate in candidates:
        ev = candidate.quick_eval
        if ev is None or not ev.instance_results:
            continue
        for result in ev.instance_results:
            makespan = float(result.makespan) if result.makespan is not None else 1e5
            iterations = float(result.iterations) if result.iterations is not None else 1e9
            current = best_per_instance.get(result.instance)
            if current is None or (makespan, iterations) < current[:2]:
                best_per_instance[result.instance] = (makespan, iterations, candidate)

    champion_counts: dict[str, int] = {}
    champion_by_hash: dict[str, Candidate] = {}
    for _, _, candidate in best_per_instance.values():
        if candidate.code_hash in excluded:
            continue
        champion_counts[candidate.code_hash] = champion_counts.get(candidate.code_hash, 0) + 1
        champion_by_hash[candidate.code_hash] = candidate

    ranked = sorted(
        champion_by_hash.values(),
        key=lambda candidate: (
            -champion_counts[candidate.code_hash],
            candidate.selection_fitness,
            candidate.code_hash,
        ),
    )
    if limit is None:
        return ranked
    return ranked[: max(0, int(limit))]


def champion_truncate(
    candidates: list[Candidate],
    target_size: int,
    elite_size: int,
) -> list[Candidate]:
    """Truncate by fitness while reserving bounded instance-champion slots.

    Diversity does not participate in survival selection. At most half of the
    non-elite slots are reserved for champions; remaining slots are filled
    strictly by quick-evaluation fitness.
    """
    if target_size <= 0:
        return []
    if len(candidates) <= target_size:
        return list(candidates)

    kept: list[Candidate] = []
    kept_hashes: set[str] = set()

    def add(candidate: Candidate) -> None:
        if candidate.code_hash not in kept_hashes:
            kept.append(candidate)
            kept_hashes.add(candidate.code_hash)

    elite_n = min(elite_size, target_size, len(candidates))
    for candidate in candidates[:elite_n]:
        add(candidate)

    champion_slots = instance_champion_limit(target_size, elite_size)
    for candidate in select_instance_champions(
        candidates,
        exclude_hashes=kept_hashes,
        limit=champion_slots,
    ):
        add(candidate)

    for candidate in candidates:
        if len(kept) >= target_size:
            break
        add(candidate)

    kept.sort(key=lambda candidate: (candidate.selection_fitness, candidate.code_hash))
    return kept
