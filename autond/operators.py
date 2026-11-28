"""Mutation / crossover / reflection / repair / init operators.

This module exposes the EoH-style operator pool to the search loop:

  - ``i1``: from-scratch initialisation
  - ``e1`` / ``e2`` / ``e1_elite``: three crossover flavours
  - ``m1`` .. ``m6``: six AutoND mutation flavours
  - ``eoh-m1`` / ``eoh-m2``: the two canonical EoH mutation semantics
  - ``mm1`` .. ``mm3``: memory-routed evidence mutations
  - ``reflection``: revise an underperforming child against the elite
  - ``repair``: minimal fix-up of a broken candidate

Each operator is a thin function over (LLMClient, prompts, parents):

- builds the prompt,
- calls the LLM,
- extracts the function definition from the model reply,
- does lightweight syntactic checks,
- returns a ``Candidate`` (or None on failure) wrapped in an
  ``OperatorOutcome``.

The actual evolutionary control flow lives in ``autond/search.py``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from .candidate import Candidate
from .llm import LLMClient, extract_function_from_response
from .prompts import (
    ALL_VARIATION_OPERATORS,
    CROSSOVER_OPERATORS,
    DEFAULT_OPERATOR_WEIGHTS,
    INIT_OPERATORS,
    MEMORY_MUTATION_OPERATORS,
    MUTATION_OPERATORS,
    system_prompt,
    crossover_difference_prompt,
    crossover_elite_prompt,
    crossover_synthesis_prompt,
    init_prompt,
    mutation_ablate_prompt,
    mutation_controlflow_prompt,
    mutation_extend_prompt,
    mutation_eoh_m1_prompt,
    mutation_eoh_m2_prompt,
    mutation_memory_risk_prompt,
    mutation_memory_specialist_prompt,
    mutation_memory_stable_prompt,
    mutation_neighborhood_prompt,
    mutation_prune_prompt,
    mutation_refactor_prompt,
    memory_summary_prompt,
    reflection_prompt,
    repair_prompt,
)
from .utils import now_iso, short_hash


# ---------------------------------------------------------------------------- #
@dataclass
class OperatorOutcome:
    candidate: Optional[Candidate]
    prompt: str
    response: str
    operator: str = ""
    error: str = ""


# ---------------------------------------------------------------------------- #
class GenerationOperators:
    """Holds the LLM client and exposes the genetic operators.

    The legacy ``mutate(parent, gen)`` and ``crossover(p1, p2, gen)``
    helpers are kept for callers that do not yet specify a variant.
    Internally they dispatch to the m3 (extend) and e2 (synthesis)
    variants respectively, which match the previous defaults.
    """

    def __init__(
        self,
        llm: LLMClient,
        *,
        prompt_log_dir: Optional[Path] = None,
        include_instance_results: bool = False,
        instance_meta: Optional[dict[str, dict]] = None,
        problem: str = "FJSP",
    ) -> None:
        self.llm = llm
        self.prompt_log_dir = prompt_log_dir
        self.include_instance_results = include_instance_results
        self.instance_meta = instance_meta or {}
        self.problem = str(problem or "FJSP").upper()
        self.evolution_memory = ""

    def set_evolution_memory(self, memory: str) -> None:
        """Set the cumulative evidence memory injected into future LLM calls."""
        self.evolution_memory = str(memory or "").strip()

    def summarize_memory(
        self,
        population: list[Candidate],
        generation: int,
        candidate_roles: dict[str, str] | None = None,
    ) -> str:
        """Analyse forced 90-second evaluations and update cumulative memory."""
        roles = candidate_roles or {}
        entries = [
            (
                c.name,
                c.code_text,
                _strip_raw_content(_evaluation_metric_dict(c, self.instance_meta)),
                (
                    f"role={roles.get(c.code_hash, 'evaluated candidate')}; "
                    f"origin={c.origin}; parents={', '.join(c.parents) or '(none)'}"
                ),
            )
            for c in population
        ]
        prompt = memory_summary_prompt(
            previous_memory=self.evolution_memory,
            population_entries=entries,
            generation=generation,
            problem=self.problem,
        )
        response = self.llm.generate(
            (
                "You are an empirical optimization researcher. Synthesize only claims "
                "supported by the supplied full-evaluation results. Return concise Markdown, "
                "not source code."
            ),
            prompt,
            label=f"memory_gen_{generation:03d}",
        )
        memory = response.text.strip()
        required = (
            "## Stable cross-instance findings",
            "## Instance- or regime-specific findings",
            "## Ineffective or harmful findings",
            "## Guidance for future variation",
        )
        if not all(section in memory for section in required):
            raise ValueError("memory response is missing one or more required sections")
        return memory

    def _metrics(self, candidate: Candidate) -> dict | None:
        return _metric_dict(
            candidate,
            include_instance_results=self.include_instance_results,
            instance_meta=self.instance_meta,
        )

    # ------------------------------------------------------------------ #
    #  Initialisation
    # ------------------------------------------------------------------ #
    def init_create(self, generation: int) -> OperatorOutcome:
        """i1: from-scratch heuristic generation."""
        prompt = init_prompt(self.problem)
        return self._call_and_build(
            prompt=prompt,
            label="init_i1",
            origin="init",
            operator="i1",
            parents=[],
            generation=generation,
        )

    # ------------------------------------------------------------------ #
    #  Variation operators (dispatcher)
    # ------------------------------------------------------------------ #
    def apply_variation(
        self,
        operator: str,
        parents: list[Candidate],
        generation: int,
    ) -> OperatorOutcome:
        """Dispatch crossover, ordinary mutation, and memory mutation operators."""
        if operator in MUTATION_OPERATORS:
            if not parents:
                return _empty_outcome(operator, "no parent supplied for mutation")
            return self._mutate_variant(operator, parents[0], generation)
        if operator in CROSSOVER_OPERATORS:
            if len(parents) < 2:
                # Fall back to mutation when only one parent is available.
                if parents:
                    return self._mutate_variant("m3", parents[0], generation)
                return _empty_outcome(operator, "no parents supplied for crossover")
            return self._crossover_variant(operator, parents[0], parents[1], generation)
        return _empty_outcome(operator, f"unknown operator: {operator!r}")

    # ------------------------------------------------------------------ #
    def _mutate_variant(
        self,
        variant: str,
        parent: Candidate,
        generation: int,
    ) -> OperatorOutcome:
        builder = _MUTATION_BUILDERS[variant]
        prompt = builder(parent.code_text, self._metrics(parent), self.problem)
        return self._call_and_build(
            prompt=prompt,
            label=f"mutation_{variant}",
            origin=f"mutation:{variant}",
            operator=variant,
            parents=[parent],
            generation=generation,
            use_memory=variant in MEMORY_MUTATION_OPERATORS,
        )

    def _crossover_variant(
        self,
        variant: str,
        parent_a: Candidate,
        parent_b: Candidate,
        generation: int,
    ) -> OperatorOutcome:
        builder = _CROSSOVER_BUILDERS[variant]
        # For e1_elite the elite must be parent_a; the search loop is
        # responsible for ordering the parents that way.
        prompt = builder(
            parent_a.code_text,
            parent_b.code_text,
            self._metrics(parent_a),
            self._metrics(parent_b),
            self.problem,
        )
        return self._call_and_build(
            prompt=prompt,
            label=f"crossover_{variant}",
            origin=f"crossover:{variant}",
            operator=variant,
            parents=[parent_a, parent_b],
            generation=generation,
        )

    # ------------------------------------------------------------------ #
    #  Backwards-compatible helpers
    # ------------------------------------------------------------------ #
    def mutate(self, parent: Candidate, generation: int) -> OperatorOutcome:
        return self._mutate_variant("m3", parent, generation)

    def crossover(
        self, parent_a: Candidate, parent_b: Candidate, generation: int
    ) -> OperatorOutcome:
        return self._crossover_variant("e2", parent_a, parent_b, generation)

    # ------------------------------------------------------------------ #
    #  Reflection / repair
    # ------------------------------------------------------------------ #
    def reflect(
        self, candidate: Candidate, elite: Candidate, generation: int
    ) -> OperatorOutcome:
        prompt = reflection_prompt(
            candidate.code_text,
            self._metrics(candidate),
            elite.code_text,
            self._metrics(elite),
            self.problem,
        )
        return self._call_and_build(
            prompt=prompt,
            label="reflection",
            origin="reflection",
            operator="reflection",
            parents=[candidate, elite],
            generation=generation,
        )

    def repair(
        self,
        broken: Candidate,
        error_log: str,
        parent: Optional[Candidate],
        generation: int,
    ) -> OperatorOutcome:
        prompt = repair_prompt(
            broken_code=broken.code_text,
            error_log=error_log,
            parent_code=parent.code_text if parent is not None else None,
            problem=self.problem,
        )
        parents = [broken] + ([parent] if parent is not None else [])
        return self._call_and_build(
            prompt=prompt,
            label="repair",
            origin="repair",
            operator="repair",
            parents=parents,
            generation=generation,
        )

    def _call_and_build(
        self,
        prompt: str,
        label: str,
        origin: str,
        operator: str,
        parents: list[Candidate],
        generation: int,
        use_memory: bool = False,
    ) -> OperatorOutcome:
        if use_memory and self.evolution_memory:
            prompt = (
                prompt.rstrip()
                + "\n\n## Advisory Evaluation Memory for This Mutation\n"
                + "This is evidence, not a mandatory recipe. The mutation goal and parent "
                + "structure take priority. Use at most the one clearly applicable finding "
                + "requested by this operator, ignore irrelevant findings, and preserve "
                + "structural diversity.\n\n"
                + self.evolution_memory
                + "\n"
            )
        try:
            response = self.llm.generate(system_prompt(self.problem), prompt, label=label)
        except Exception as exc:  # noqa: BLE001 - we want to capture any LLM error
            return OperatorOutcome(
                candidate=None,
                prompt=prompt,
                response="",
                operator=operator,
                error=f"LLM error: {exc!r}",
            )

        function_text = extract_function_from_response(response.text)
        if not function_text:
            return OperatorOutcome(
                candidate=None,
                prompt=prompt,
                response=response.text,
                operator=operator,
                error="Could not extract a `void tabu_search(...)` block",
            )

        valid, why = validate_function_text(function_text, self.problem)
        if not valid:
            return OperatorOutcome(
                candidate=None,
                prompt=prompt,
                response=response.text,
                operator=operator,
                error=f"Function check failed: {why}",
            )

        name = _build_name(operator or origin, parents, function_text, generation)
        candidate = Candidate(
            code_text=function_text + ("\n" if not function_text.endswith("\n") else ""),
            name=name,
            origin=origin,
            parents=[p.name for p in parents],
            generation=generation,
            prompt=prompt,
            response=response.text,
        )
        return OperatorOutcome(
            candidate=candidate,
            prompt=prompt,
            response=response.text,
            operator=operator,
        )


# ---------------------------------------------------------------------------- #
#  Operator dispatch tables
# ---------------------------------------------------------------------------- #


_MutationBuilder = Callable[[str, Optional[dict], str], str]
_CrossoverBuilder = Callable[[str, str, Optional[dict], Optional[dict], str], str]


_MUTATION_BUILDERS: dict[str, _MutationBuilder] = {
    "m1": mutation_neighborhood_prompt,
    "m2": mutation_prune_prompt,
    "m3": mutation_extend_prompt,
    "m4": mutation_ablate_prompt,
    "m5": mutation_controlflow_prompt,
    "m6": mutation_refactor_prompt,
    "eoh-m1": mutation_eoh_m1_prompt,
    "eoh-m2": mutation_eoh_m2_prompt,
    "mm1": mutation_memory_stable_prompt,
    "mm2": mutation_memory_risk_prompt,
    "mm3": mutation_memory_specialist_prompt,
}


_CROSSOVER_BUILDERS: dict[str, _CrossoverBuilder] = {
    "e1": crossover_difference_prompt,
    "e2": crossover_synthesis_prompt,
    "e1_elite": crossover_elite_prompt,
}


def _empty_outcome(operator: str, error: str) -> OperatorOutcome:
    return OperatorOutcome(
        candidate=None,
        prompt="",
        response="",
        operator=operator,
        error=error,
    )


# ---------------------------------------------------------------------------- #
_FORBIDDEN_PATTERNS = (
    ("#include", re.compile(r"(?m)^\s*#\s*include\b")),
    ("int main", re.compile(r"\bint\s+main\s*\(")),
    ("namespace", re.compile(r"\bnamespace\b")),
    ("class", re.compile(r"\bclass\b")),
    # Local structs remain allowed for compatibility with existing candidates.
    ("extern", re.compile(r"\bextern\b")),
    ("::operator", re.compile(r"::\s*operator\b")),
)

_CPP_COMMENT_OR_LITERAL_RE = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"|'(?:\\.|[^'\\])*'",
    re.DOTALL,
)


def _cpp_code_only(text: str) -> str:
    """Remove comments and literals before checking standalone C++ tokens."""
    return _CPP_COMMENT_OR_LITERAL_RE.sub(" ", text)


def validate_function_text(text: str, problem: str = "FJSP") -> tuple[bool, str]:
    """Lightweight syntactic checks before we hand the code to the compiler."""
    stripped = text.strip()
    if not stripped.startswith("void tabu_search"):
        return False, "missing 'void tabu_search' prefix"

    if "Solution& sol" not in stripped:
        return False, "signature missing 'Solution& sol'"

    if "std::vector<Block>" not in stripped and "vector<Block>" not in stripped:
        return False, "signature missing blocks parameter"

    if "SearchState& state" not in stripped:
        return False, "signature missing 'SearchState& state'"

    open_braces = stripped.count("{")
    close_braces = stripped.count("}")
    if open_braces != close_braces or open_braces == 0:
        return False, f"unbalanced braces ({open_braces} open vs {close_braces} close)"

    code_only = _cpp_code_only(stripped)
    for token, pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(code_only):
            return False, f"contains forbidden token: {token!r}"

    if "while (true)" in stripped or "while(true)" in stripped or "for (;;)" in stripped:
        return False, "contains an unconditional infinite loop"

    return True, "ok"


# ---------------------------------------------------------------------------- #
def _metric_dict(
    candidate: Candidate,
    *,
    include_instance_results: bool = False,
    instance_meta: dict[str, dict] | None = None,
) -> dict | None:
    ev = candidate.quick_eval
    if ev is None:
        return None
    out: dict = {
        "eval_scope": "quick_evaluation selection",
        "fitness": round(ev.fitness, 4),
        "mean_gap_pct": ev.mean_gap_pct,
        "n_successful": ev.n_successful,
        "n_crashed": ev.n_crashed,
        "n_timed_out": ev.n_timed_out,
    }
    if include_instance_results and ev.instance_results:
        meta = instance_meta or {}
        out["instance_results"] = [
            {
                "instance": r.instance,
                "n_jobs": meta.get(r.instance, {}).get("n_jobs"),
                "n_machines": meta.get(r.instance, {}).get("n_machines"),
                "lower_bound": r.lower_bound,
                "makespan": r.makespan,
                "gap_pct": round(r.gap_pct, 2) if r.gap_pct is not None else None,
                "best_time": round(r.best_time, 2) if r.best_time is not None else None,
                "iterations": r.iterations,
                "rank": candidate.instance_ranks.get(r.instance),
            }
            for r in ev.instance_results
            if not r.crashed and not r.timed_out
        ]
    return out


def _evaluation_metric_dict(
    candidate: Candidate,
    instance_meta: dict[str, dict] | None = None,
) -> dict | None:
    """Return only full-evaluation evidence for periodic analysis."""
    ev = candidate.evaluation_eval
    if ev is None:
        return None
    meta = instance_meta or {}
    out: dict = {
        "eval_scope": "90-second full evaluation",
        "fitness": round(ev.fitness, 4),
        "mean_gap_pct": ev.mean_gap_pct,
        "n_instances": ev.n_instances or len(ev.instance_results),
        "n_successful": ev.n_successful,
        "n_crashed": ev.n_crashed,
        "n_timed_out": ev.n_timed_out,
        "compile_ok": ev.compile_ok,
        "eval_seconds": ev.eval_seconds,
    }
    if ev.instance_results:
        out["instance_results"] = [
            {
                "instance": r.instance,
                "n_jobs": meta.get(r.instance, {}).get("n_jobs"),
                "n_machines": meta.get(r.instance, {}).get("n_machines"),
                "lower_bound": r.lower_bound,
                "makespan": r.makespan,
                "gap_pct": round(r.gap_pct, 2) if r.gap_pct is not None else None,
                "best_time": round(r.best_time, 2) if r.best_time is not None else None,
                "iterations": r.iterations,
                "crashed": r.crashed,
                "timed_out": r.timed_out,
            }
            for r in ev.instance_results
        ]
    return out


def _strip_raw_content(metrics: dict | None) -> dict | None:
    """Return a copy of ``metrics`` with ``raw_content`` removed from each instance entry."""
    if not metrics or not metrics.get("instance_results"):
        return metrics
    return {
        **metrics,
        "instance_results": [
            {k: v for k, v in r.items() if k != "raw_content"}
            for r in metrics["instance_results"]
        ],
    }


_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def _extract_lineage(candidate: Candidate) -> str:
    """Extract the operator lineage chain from a candidate's name.

    E.g. "g002_m3_i1_e2_ab12cd34" -> "m3_i1_e2"
         "seed_N5" -> "N5"
    """
    name = candidate.name
    # Seed candidates: "seed_N5" -> "N5"
    if name.startswith("seed_"):
        return name[5:]
    # Framework candidates: "g002_m3_i1_e2_ab12cd34"
    # Skip generation prefix (g000) and final hash (last segment)
    parts = name.split("_")
    if len(parts) >= 3:
        return "_".join(parts[1:-1])
    return parts[-1][:6] if parts else "x"


def _build_name(operator: str, parents: list[Candidate], code: str, generation: int) -> str:
    op_tag = _NAME_RE.sub("_", operator) or "op"
    if parents:
        # Keep names informative but bounded; full ancestry is recorded in lineage.jsonl.
        parent_lineage = "+".join(_compact_lineage(_extract_lineage(p)) for p in parents)
        return f"g{generation:03d}_{op_tag}_{parent_lineage}_{short_hash(code, 8)}"
    return f"g{generation:03d}_{op_tag}_{short_hash(code, 8)}"


def _compact_lineage(lineage: str, max_parts: int = 4, max_chars: int = 36) -> str:
    parts = [p for p in lineage.split("_") if p]
    compact = "_".join(parts[:max_parts]) if parts else "x"
    compact = _NAME_RE.sub("_", compact).strip("_") or "x"
    return compact[:max_chars].rstrip("_") or "x"


# Re-export operator pools for the search loop.
__all__ = [
    "GenerationOperators",
    "OperatorOutcome",
    "ALL_VARIATION_OPERATORS",
    "CROSSOVER_OPERATORS",
    "MUTATION_OPERATORS",
    "INIT_OPERATORS",
    "MEMORY_MUTATION_OPERATORS",
    "DEFAULT_OPERATOR_WEIGHTS",
    "validate_function_text",
]
