"""Candidate solver variants and their evaluation results."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .utils import now_iso, sha256_text


_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def candidate_code_filename(name: str, code_hash: str | None = None, max_stem: int = 96) -> str:
    """Return a Windows-safe, bounded filename for persisted candidate code."""
    safe_name = _SAFE_FILENAME_RE.sub("_", name).strip("._-") or "candidate"
    suffix = (code_hash or sha256_text(name))[:12]
    reserved = len(suffix) + 1
    prefix_len = max(16, max_stem - reserved)
    if len(safe_name) > prefix_len:
        safe_name = safe_name[:prefix_len].rstrip("._-") or "candidate"
    if safe_name.endswith(suffix):
        stem = safe_name
    else:
        stem = f"{safe_name}_{suffix}"
    return f"{stem}.cpp"


@dataclass
class InstanceResult:
    instance: str
    lower_bound: int | None
    makespan: int | float | None
    best_time: float | None
    iterations: int | None
    fitness: float
    timed_out: bool = False
    crashed: bool = False
    raw_stdout: str = ""

    @property
    def gap_pct(self) -> float | None:
        if self.lower_bound is None or self.makespan is None or self.lower_bound <= 0:
            return None
        return 100.0 * (self.makespan - self.lower_bound) / self.lower_bound

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InstanceResult":
        return cls(
            instance=data["instance"],
            lower_bound=data.get("lower_bound"),
            makespan=data.get("makespan"),
            best_time=data.get("best_time"),
            iterations=data.get("iterations"),
            fitness=data.get("fitness", 1e5),
            timed_out=data.get("timed_out", False),
            crashed=data.get("crashed", False),
            raw_stdout=data.get("raw_stdout", ""),
        )


@dataclass
class EvaluationResult:
    """Aggregate result from running a candidate against a set of instances."""

    fitness: float                       # mean per-instance fitness (lower is better)
    instance_results: list[InstanceResult] = field(default_factory=list)
    n_instances: int = 0
    n_successful: int = 0
    n_crashed: int = 0
    n_timed_out: int = 0
    total_iterations: int = 0
    mean_gap_pct: float | None = None
    cache_hit: bool = False
    compile_ok: bool = True
    compile_log: str = ""
    eval_seconds: float = 0.0
    config_signature: str = ""

    @property
    def repair_log(self) -> str:
        if not self.compile_ok or not (self.n_timed_out or self.n_crashed):
            return self.compile_log or "(no compile or runtime log)"
        failure = next((r for r in self.instance_results if r.timed_out or r.crashed), None)
        summary = (
            f"Instance failures: {self.n_timed_out} timed out and "
            f"{self.n_crashed} crashed out of {self.n_instances}."
        )
        if failure is not None and failure.raw_stdout:
            summary += f"\nExample ({failure.instance}): {failure.raw_stdout[-1000:]}"
        return summary

    def to_dict(self) -> dict[str, Any]:
        return {
            "fitness": self.fitness,
            "n_instances": self.n_instances,
            "n_successful": self.n_successful,
            "n_crashed": self.n_crashed,
            "n_timed_out": self.n_timed_out,
            "total_iterations": self.total_iterations,
            "mean_gap_pct": self.mean_gap_pct,
            "cache_hit": self.cache_hit,
            "compile_ok": self.compile_ok,
            "compile_log": self.compile_log,
            "eval_seconds": self.eval_seconds,
            "config_signature": self.config_signature,
            "instance_results": [
                {
                    "instance": r.instance,
                    "lower_bound": r.lower_bound,
                    "makespan": r.makespan,
                    "best_time": r.best_time,
                    "iterations": r.iterations,
                    "fitness": r.fitness,
                    "gap_pct": r.gap_pct,
                    "timed_out": r.timed_out,
                    "crashed": r.crashed,
                }
                for r in self.instance_results
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "EvaluationResult | None":
        if data is None:
            return None
        instance_results = [
            InstanceResult.from_dict(r)
            for r in data.get("instance_results", [])
        ]
        return cls(
            fitness=data.get("fitness", 1e6),
            instance_results=instance_results,
            n_instances=data.get("n_instances", len(instance_results)),
            n_successful=data.get("n_successful", 0),
            n_crashed=data.get("n_crashed", 0),
            n_timed_out=data.get("n_timed_out", 0),
            total_iterations=data.get("total_iterations", 0),
            mean_gap_pct=data.get("mean_gap_pct"),
            cache_hit=data.get("cache_hit", True),
            compile_ok=data.get("compile_ok", True),
            compile_log=data.get("compile_log", ""),
            eval_seconds=data.get("eval_seconds", 0.0),
            config_signature=data.get("config_signature", ""),
        )


@dataclass
class Candidate:
    """A solver variant produced by either a seed or an LLM operator."""

    code_text: str
    name: str
    origin: str = "unknown"        # "seed" | "mutation" | "crossover" | "reflection" | "repair"
    parents: list[str] = field(default_factory=list)
    generation: int = 0
    prompt: str = ""
    response: str = ""
    notes: str = ""
    created_at: str = field(default_factory=now_iso)
    quick_eval: EvaluationResult | None = None
    evaluation_eval: EvaluationResult | None = None
    # Raw quick passes for auditing only; quick_eval is the latest pass.
    quick_eval_history: list[EvaluationResult] = field(default_factory=list)
    diversity_evals: list[EvaluationResult] = field(default_factory=list)
    instance_ranks: dict[str, int] = field(default_factory=dict)  # instance -> rank (1-based, within population)

    @property
    def code_hash(self) -> str:
        return sha256_text(self.code_text)

    @property
    def short_hash(self) -> str:
        return self.code_hash[:12]

    @property
    def behavior_vector(self) -> tuple[float, ...]:
        """Per-instance (makespan, best_iter) averaged across multiple seeds.

        Averaging over seeds filters out RNG-shift artifacts: two candidates
        with the same algorithmic logic but different random-call patterns
        will converge to similar vectors, while genuinely different strategies
        will remain distinguishable.

        Returns an empty tuple when no evaluation results are available.
        """
        all_evals: list[EvaluationResult] = []
        if self.quick_eval and self.quick_eval.instance_results:
            all_evals.append(self.quick_eval)
        all_evals.extend(e for e in self.diversity_evals if e.instance_results)

        if not all_evals:
            return ()

        n_instances = len(all_evals[0].instance_results)
        vec: list[float] = []
        for i in range(n_instances):
            makespans: list[float] = []
            iters: list[float] = []
            for ev in all_evals:
                if i < len(ev.instance_results):
                    r = ev.instance_results[i]
                    makespans.append(float(r.makespan) if r.makespan is not None else 1e5)
                    iters.append(float(r.iterations) if r.iterations is not None else 0.0)
            vec.append(sum(makespans) / len(makespans) if makespans else 1e5)
            vec.append(sum(iters) / len(iters) if iters else 0.0)
        return tuple(vec)

    @property
    def best_fitness(self) -> float:
        """Fitness used by the main evolutionary loop.

        quick_evaluation and evaluation runs use different time limits,
        so they are not comparable for survival or parent selection.  Keep the
        main search on the quick_evaluation scale after a candidate has
        been evaluated.
        """
        return self.selection_fitness

    @property
    def selection_fitness(self) -> float:
        return self.quick_eval.fitness if self.quick_eval is not None else float("inf")

    @property
    def evaluation_fitness(self) -> float:
        return self.evaluation_eval.fitness if self.evaluation_eval is not None else float("inf")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "origin": self.origin,
            "parents": self.parents,
            "generation": self.generation,
            "code_hash": self.code_hash,
            "created_at": self.created_at,
            "notes": self.notes,
            "best_fitness": self.best_fitness,
            "selection_fitness": self.selection_fitness,
            "evaluation_fitness": (
                self.evaluation_fitness if self.evaluation_fitness != float("inf") else None
            ),
            "quick_eval": self.quick_eval.to_dict() if self.quick_eval else None,
            "quick_eval_history": [ev.to_dict() for ev in self.quick_eval_history],
            "evaluation_eval": self.evaluation_eval.to_dict() if self.evaluation_eval else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], code_text: str) -> "Candidate":
        history = [
            EvaluationResult.from_dict(ev)
            for ev in data.get("quick_eval_history", [])
            if ev is not None
        ]
        return cls(
            code_text=code_text,
            name=data["name"],
            origin=data.get("origin", "unknown"),
            parents=list(data.get("parents", [])),
            generation=data.get("generation", 0),
            notes=data.get("notes", ""),
            created_at=data.get("created_at", now_iso()),
            # Older checkpoints may store an aggregate. Recover the latest
            # raw result when available so historical means never drive selection.
            quick_eval=history[-1] if history else EvaluationResult.from_dict(data.get("quick_eval")),
            evaluation_eval=EvaluationResult.from_dict(
                data.get("evaluation_eval") or data.get("validation" + "_eval")
            ),
            quick_eval_history=history,
        )

    def write_code(self, target_dir: Path) -> Path:
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / candidate_code_filename(self.name, self.code_hash)
        path.write_text(self.code_text, encoding="utf-8")
        return path
