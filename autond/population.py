"""Elitist population container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from pathlib import Path

from .candidate import Candidate, candidate_code_filename
from .diversity import champion_truncate


@dataclass
class Population:
    """Sorted by quick-evaluation fitness ascending; supports elitist selection."""

    members: list[Candidate] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    def add(self, candidate: Candidate) -> None:
        # Avoid storing exact duplicates (same code hash).
        existing_hashes = {m.code_hash for m in self.members}
        if candidate.code_hash in existing_hashes:
            return
        self.members.append(candidate)
        self._sort()

    def add_many(self, candidates: Iterable[Candidate]) -> None:
        for c in candidates:
            self.add(c)

    def _sort(self) -> None:
        self.members.sort(key=lambda c: (c.selection_fitness, c.code_hash))

    # ------------------------------------------------------------------ #
    def best(self) -> Optional[Candidate]:
        return self.members[0] if self.members else None

    def top_k(self, k: int) -> list[Candidate]:
        return self.members[: max(0, k)]

    def truncate_to(self, k: int) -> None:
        if k < 0:
            return
        self.members = self.members[:k]

    def truncate_with_instance_champions(
        self,
        k: int,
        elite_size: int,
    ) -> None:
        """Truncate by fitness while preserving a bounded set of specialists."""
        if k < 0 or len(self.members) <= k:
            return
        self.members = champion_truncate(
            self.members,
            target_size=k,
            elite_size=elite_size,
        )

    def select_parents(self, n: int, rng) -> list[Candidate]:
        """Tournament selection without replacement.

        Falls back to elitist selection if the population is small.
        """
        if not self.members:
            return []
        if n >= len(self.members):
            return list(self.members)
        chosen: list[Candidate] = []
        used: set[str] = set()
        attempts = 0
        max_attempts = n * 10
        tournament_size = min(3, len(self.members))
        while len(chosen) < n and attempts < max_attempts:
            attempts += 1
            sample = rng.sample(self.members, k=tournament_size)
            sample.sort(key=lambda c: c.selection_fitness)
            winner = sample[0]
            if winner.code_hash not in used:
                used.add(winner.code_hash)
                chosen.append(winner)
        # Fallback: pad with elites if we still didn't fill the quota.
        for c in self.members:
            if len(chosen) >= n:
                break
            if c.code_hash not in used:
                chosen.append(c)
                used.add(c.code_hash)
        return chosen

    def __len__(self) -> int:
        return len(self.members)

    def to_dict_list(self) -> list[dict]:
        return [c.to_dict() for c in self.members]

    @classmethod
    def from_snapshot(cls, members_data: list[dict], code_dir: Path) -> "Population":
        population = cls()
        for data in members_data:
            name = data.get("name")
            if not name:
                continue
            code_hash = data.get("code_hash")
            candidates = []
            if code_hash:
                candidates.append(code_dir / candidate_code_filename(name, code_hash))
            candidates.append(code_dir / f"{name}.cpp")
            code_path = next((path for path in candidates if path.exists()), None)
            if code_path is None:
                continue
            candidate = Candidate.from_dict(
                data,
                code_text=code_path.read_text(encoding="utf-8"),
            )
            population.add(candidate)
        return population
