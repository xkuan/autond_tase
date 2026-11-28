"""Elitist evolutionary search loop.

Algorithm sketch (single experiment run):

  1. Load seed-neighbor candidates (default: N5..N8), OR when none are
     configured, generate initial candidates via the i1 (init) operator.
  2. Evaluate each initial candidate under the quick_evaluation spec.
  3. Form the initial population (cap at ``population_size``).
  4. For each generation 1..G:
       - Build a variation-operator plan with:
           * weighted sampling,
           * per-generation quotas to avoid operator collapse,
           * phase scheduling (early exploration, late exploitation),
           * fixed operator weights with stage-dependent scheduling.
       - Route parents according to operator type
         (e.g. elite-biased for ``e1_elite``).
       - Produce offspring via the chosen operator (LLM calls).
       - For each offspring:
           * compile + evaluate quick.
           * If compile/evaluation fails, attempt up to ``repair_attempts``
             repair calls.
           * Optionally run a reflection step against the current elite.
       - Merge offspring into the population.
       - Keep the top ``population_size``; the top ``elite_size`` are
         the *elites* and are guaranteed to survive intact.
  5. Run the evaluation pass on the current elites once at the end.
  6. Persist a checkpoint, lineage log and prompt logs every generation.
"""

from __future__ import annotations

import copy
import csv
import json
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from .candidate import Candidate
from .config import FrameworkConfig
from .diversity import (
    gap_vector_l1_distance,
    instance_champion_limit,
    select_instance_champions,
)
from .evaluator import Evaluator
from .final_test import discover_evaluation_instances, run_algorithm_on_instances
from .llm import LLMClient
from .operators import (
    ALL_VARIATION_OPERATORS,
    CROSSOVER_OPERATORS,
    DEFAULT_OPERATOR_WEIGHTS,
    MEMORY_MUTATION_OPERATORS,
    MUTATION_OPERATORS,
    GenerationOperators,
    OperatorOutcome,
)
from .population import Population
from .seeds import load_seed, load_seeds
from .utils import (
    append_jsonl,
    ensure_dir,
    now_iso,
    read_json,
    write_json,
)


# ---------------------------------------------------------------------------- #
@dataclass
class GenerationStats:
    generation: int
    n_offspring_attempted: int
    n_offspring_accepted: int
    n_repair_attempts: int
    n_reflection_attempts: int
    best_fitness: float
    elite_fitnesses: list[float]
    operator_plan: list[str]
    operator_weights: dict[str, float]
    operator_attempts: dict[str, int]
    operator_accepts: dict[str, int]
    n_elite_reevaluations: int = 0


# ---------------------------------------------------------------------------- #
class EvolutionarySearch:
    def __init__(self, config: FrameworkConfig) -> None:
        self.config = config
        self.evaluator = Evaluator(config)
        self.experiment_dir = ensure_dir(config.evolution_dir)
        self.llm = LLMClient(
            config.llm,
            log_dir=self.experiment_dir / "prompts",
        )
        self._instance_meta = self._build_instance_meta()
        self.operators = GenerationOperators(
            self.llm,
            prompt_log_dir=self.experiment_dir / "prompts",
            include_instance_results=config.search.prompt_instance_results,
            instance_meta=self._instance_meta,
            problem=config.problem,
        )
        self.rng = random.Random(config.search.rng_seed)
        self.population = Population()
        self._lineage_path = self.experiment_dir / "lineage.jsonl"
        self._stats_path = self.experiment_dir / "generations.jsonl"
        self._memory_path = self.experiment_dir / "memory.json"
        self._memory_history_path = self.experiment_dir / "memory_history.jsonl"
        self._operator_rotation = 0
        self._e2_pairs_used: set[tuple[str, str]] = set()
        self._base_operator_weights = self._init_operator_weights()

    # ------------------------------------------------------------------ #
    def run(self) -> Population:
        start_gen = 1
        if self.config.search.resume:
            self._record_run_metadata(resume=True)
            resumed_gen = self._load_resume_state()
            start_gen = resumed_gen + 1
        else:
            self._record_run_metadata(resume=False)
            self._init_population()

        n_gens = self.config.search.n_generations
        no_improve = 0
        prev_best = self._best_fitness()

        for gen in range(start_gen, n_gens + 1):
            stats = self._run_generation(gen)

            if self._should_run_analysis(gen):
                self._analysis_pass(gen)

            self._snapshot(gen, stats)

            current_best = self._best_fitness()
            if current_best + 1e-9 < prev_best:
                no_improve = 0
                prev_best = current_best
            else:
                no_improve += 1
            if (
                self.config.search.early_stop_no_improve > 0
                and no_improve >= self.config.search.early_stop_no_improve
            ):
                break

        self._evaluation_pass()
        self._final_snapshot()
        self._run_evolution_final_validation()
        return self.population

    # ------------------------------------------------------------------ #
    def _record_run_metadata(self, *, resume: bool) -> None:
        metadata_path = self.experiment_dir / "experiment.json"
        previous = read_json(metadata_path) if resume and metadata_path.exists() else {}
        meta = {
            "method": "autond",
            "experiment_name": self.config.experiment_name,
            "started_at": previous.get("started_at", now_iso()),
            "config": self.config.to_dict(),
            "generation_budget": self.config.search.n_generations,
            "llm_provider": self.llm.provider,
            "resume": resume,
        }
        if resume:
            meta["resumed_at"] = now_iso()
        write_json(self.experiment_dir / "experiment.json", meta)
        if not resume:
            # Reset per-run logs so repeated non-resume runs on the same experiment name don't mix.
            self._lineage_path.write_text("", encoding="utf-8")
            self._stats_path.write_text("", encoding="utf-8")
            (self.experiment_dir / "log.jsonl").write_text("", encoding="utf-8")
            self._memory_history_path.write_text("", encoding="utf-8")
            self._memory_path.unlink(missing_ok=True)

    def _load_resume_state(self) -> int:
        snapshot_dir = self._find_resume_snapshot()
        payload = read_json(snapshot_dir / "population.json")
        self.evaluator.restore_seed_rng_state(payload.get("evaluation_seed_rng_state"))
        resumed_gen = int(payload.get("generation", 0))
        population = Population.from_snapshot(
            payload.get("members", []),
            snapshot_dir / "code",
        )
        if len(population) == 0:
            raise RuntimeError(f"Resume snapshot has no loadable candidates: {snapshot_dir}")
        self.population = population
        self.population.truncate_to(self.config.search.population_size)
        self._compute_instance_rankings()
        self._load_evolution_memory(resumed_gen)
        self._log(
            f"Resumed from {snapshot_dir} "
            f"(generation={resumed_gen}, population={len(self.population)})"
        )
        return resumed_gen

    def _load_evolution_memory(self, resumed_gen: int) -> None:
        """Restore the newest memory that existed at or before the snapshot."""
        if not self.config.search.use_evolution_memory or not self._memory_history_path.exists():
            return
        latest: dict | None = None
        for line in self._memory_history_path.read_text(encoding="utf-8").splitlines():
            try:
                record = json.loads(line)
            except Exception:
                continue
            if int(record.get("generation", -1)) <= resumed_gen and record.get("memory"):
                latest = record
        if latest is not None:
            self.operators.set_evolution_memory(str(latest["memory"]))
            self._log(f"Loaded evolution memory from generation {latest['generation']}")

    def _find_resume_snapshot(self) -> Path:
        requested = int(self.config.search.resume_from_generation or 0)
        if requested > 0:
            snapshot_dir = self.experiment_dir / f"gen_{requested:03d}"
            if not (snapshot_dir / "population.json").exists():
                raise FileNotFoundError(f"Resume snapshot not found: {snapshot_dir}")
            if not self._snapshot_is_complete(snapshot_dir):
                raise RuntimeError(f"Resume snapshot is incomplete: {snapshot_dir}")
            return snapshot_dir

        candidates: list[tuple[int, Path]] = []
        for path in self.experiment_dir.glob("gen_*"):
            if not path.is_dir() or not (path / "population.json").exists():
                continue
            if not self._snapshot_is_complete(path):
                continue
            match = re.fullmatch(r"gen_(\d+)", path.name)
            if match:
                candidates.append((int(match.group(1)), path))
        if not candidates:
            raise FileNotFoundError(
                f"No complete generation snapshots found under {self.experiment_dir}"
            )
        return max(candidates, key=lambda item: item[0])[1]

    def _snapshot_is_complete(self, snapshot_dir: Path) -> bool:
        try:
            payload = read_json(snapshot_dir / "population.json")
        except Exception:
            return False
        members = payload.get("members", [])
        if not members:
            return False
        population = Population.from_snapshot(members, snapshot_dir / "code")
        return len(population) == len(members)

    def _init_population(self) -> None:
        if self.config.seed_neighbors:
            self._init_from_seeds()
        target = self.config.search.population_size
        if len(self.population) < target:
            self._init_from_llm(target - len(self.population))
        self.population.truncate_to(target)
        self._compute_instance_rankings()
        self._log(f"Initial population size: {len(self.population)}")

    def run_final_validation_only(self) -> None:
        """Supplement final validation outputs from the latest checkpoint."""
        resumed_gen = self._load_resume_state()
        self._log(f"\n=== Supplementing final validation from generation {resumed_gen} ===")
        final_path = self.experiment_dir / "final" / "best.json"
        saved_elites = Population()
        if final_path.exists():
            payload = read_json(final_path)
            saved_elites = Population.from_snapshot(
                payload.get("elites", []),
                self.experiment_dir / f"gen_{resumed_gen:03d}" / "code",
            )
        finalists = self._top_non_seed_quick_candidates(self.config.search.elite_size)
        saved_by_hash = {candidate.code_hash: candidate for candidate in saved_elites.members}
        if (
            finalists
            and set(saved_by_hash) == {candidate.code_hash for candidate in finalists}
            and all(candidate.evaluation_eval is not None for candidate in saved_elites.members)
        ):
            for candidate in finalists:
                candidate.evaluation_eval = saved_by_hash[candidate.code_hash].evaluation_eval
            self._log(f"Reusing {len(finalists)} saved final elite evaluations; preserving original Top3")
        else:
            self._evaluation_pass()
            self._final_snapshot()
        self._run_evolution_final_validation()

    def _init_from_seeds(self) -> None:
        self._log("Loading seed neighbors: " + ", ".join(self.config.seed_neighbors))
        seeds = load_seeds(self.config.seed_neighbors, self.config.seeds_dir)
        for seed in seeds:
            ev = self.evaluator.evaluate_candidate(seed, mode="quick_evaluation")
            self._log(
                f"  seed {seed.name}: fitness={ev.fitness:.4f} "
                f"(succ={ev.n_successful}/{ev.n_instances}, "
                f"compile_ok={ev.compile_ok}, cache={ev.cache_hit})"
            )
            self.population.add(seed)
            self._record_lineage(seed, "initial_seed")

    def _init_from_llm(self, count: int) -> None:
        target = count
        require_full_eval = self.config.problem == "FJSP"
        self._log(f"Generating {target} initial candidates via i1 operator")

        from concurrent.futures import ThreadPoolExecutor

        max_workers = max(1, int(self.config.search.offspring_max_workers))
        n_workers = min(max_workers, target) if target > 0 else 1
        self._log(f"  Dispatching {target} init LLM calls (workers={n_workers})")

        if n_workers > 1 and target > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                outcomes = list(pool.map(lambda _i: self.operators.init_create(generation=0), range(target)))
        else:
            outcomes = [self.operators.init_create(generation=0) for _ in range(target)]

        for i, outcome in enumerate(outcomes):
            if outcome.candidate is None:
                self._log(f"  [init {i+1}/{target}] i1 failed: {outcome.error}")
                continue

            cand = outcome.candidate
            ev = self.evaluator.evaluate_candidate(cand, mode="quick_evaluation")
            self._record_lineage(cand, "init_i1", outcome=outcome, eval_label="quick_evaluation", eval_result=ev)

            if (not ev.compile_ok or ev.fitness >= 1e5
                    or (require_full_eval and ev.n_successful != ev.n_instances)):
                repaired = self._try_repair(cand, ev, cand, 0, require_full_eval=require_full_eval)
                if repaired is None:
                    self._log(f"  [init {i+1}/{target}] discarded after repair")
                    continue
                cand = repaired

            self.population.add(cand)
            self._log(
                f"  [init {i+1}/{target}] accepted {cand.name} "
                f"fitness={cand.selection_fitness:.4f}"
            )

    # ------------------------------------------------------------------ #
    def _run_generation(self, gen: int) -> GenerationStats:
        self._log(f"\n=== Generation {gen} ===")
        self.operators.include_instance_results = self.config.search.prompt_instance_results
        # Freeze the previous generation's elite set, refresh it once, then
        # choose parents and expose the fresh per-instance results to the LLM.
        n_elite_reevaluations = self._reevaluate_elites()
        self._compute_instance_rankings()
        attempted = accepted = repair_attempts_used = reflection_attempts_used = 0

        offspring: list[Candidate] = []
        n_offspring = self.config.search.n_offspring
        operator_weights = self._compute_operator_weights(gen)
        operator_plan = self._build_operator_plan(n_offspring, operator_weights)
        operator_attempts: dict[str, int] = defaultdict(int)
        operator_accepts: dict[str, int] = defaultdict(int)
        self._e2_pairs_used.clear()

        # 1) Sequentially: pick parents per slot (RNG-deterministic, cheap).
        slot_tasks: list[tuple[int, str, list[Candidate]]] = []
        for slot, operator in enumerate(operator_plan):
            parents = self._select_parents_for_operator(operator)
            if not parents:
                break
            slot_tasks.append((slot, operator, parents))
            attempted += 1

        # 2) Concurrently: dispatch LLM offspring calls.
        from concurrent.futures import ThreadPoolExecutor

        max_workers = max(1, int(self.config.search.offspring_max_workers))
        n_workers = min(max_workers, len(slot_tasks)) if slot_tasks else 1
        if slot_tasks:
            self._log(
                f"  Dispatching {len(slot_tasks)} offspring LLM calls (workers={n_workers})"
            )

        if n_workers > 1 and len(slot_tasks) > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                outcomes = list(
                    pool.map(
                        lambda t: self._produce_offspring(t[1], t[2], gen),
                        slot_tasks,
                    )
                )
        else:
            outcomes = [self._produce_offspring(op, par, gen) for _, op, par in slot_tasks]

        # 3) Sequentially: evaluate, repair, reflect, accept.
        for (slot, operator, parents), outcome in zip(slot_tasks, outcomes):
            resolved_operator = outcome.operator or operator
            operator_attempts[resolved_operator] += 1
            if outcome.candidate is None:
                self._log(
                    f"  [{slot+1}/{n_offspring}] op={resolved_operator} failed: {outcome.error}"
                )
                continue

            cand = outcome.candidate
            ev = self.evaluator.evaluate_candidate(cand, mode="quick_evaluation")
            self._record_lineage(cand, "offspring", outcome=outcome, eval_label="quick_evaluation", eval_result=ev)

            if not ev.compile_ok or ev.fitness >= 1e5:
                cand = self._try_repair(cand, ev, parents[0], gen)
                repair_attempts_used += 1
                if cand is None:
                    self._log(
                        f"  [{slot+1}/{n_offspring}] op={resolved_operator} "
                        f"discarded after repair attempts"
                    )
                    continue

            if (
                self.config.search.use_reflection
                and self.population.best() is not None
                and cand.selection_fitness > self.population.best().selection_fitness  # type: ignore[union-attr]
            ):
                reflected = self._reflect(cand, gen)
                reflection_attempts_used += 1
                if reflected is not None and reflected.selection_fitness < cand.selection_fitness:
                    cand = reflected

            offspring.append(cand)
            accepted += 1
            operator_accepts[resolved_operator] += 1
            self._log(
                f"  [{slot+1}/{n_offspring}] op={resolved_operator} accepted {cand.name} "
                f"fitness={cand.selection_fitness:.4f}"
            )

        for cand in offspring:
            self.population.add(cand)

        # Diversity is used only for crossover parent selection. Survival is
        # fitness-based, with optional instance-champion protection.
        if self.config.search.protect_instance_champions:
            self.population.truncate_with_instance_champions(
                self.config.search.population_size,
                elite_size=self.config.search.elite_size,
            )
        else:
            self.population.truncate_to(self.config.search.population_size)

        self._compute_instance_rankings()
        elites = self.population.top_k(self.config.search.elite_size)
        self._log_population_ranking(gen)
        tracked_ops = sorted(set(operator_weights) | set(operator_attempts) | set(operator_accepts))
        return GenerationStats(
            generation=gen,
            n_offspring_attempted=attempted,
            n_offspring_accepted=accepted,
            n_repair_attempts=repair_attempts_used,
            n_reflection_attempts=reflection_attempts_used,
            best_fitness=self._best_fitness(),
            elite_fitnesses=[c.selection_fitness for c in elites],
            operator_plan=operator_plan,
            operator_weights={op: round(operator_weights.get(op, 0.0), 4) for op in tracked_ops},
            operator_attempts={op: operator_attempts.get(op, 0) for op in tracked_ops},
            operator_accepts={op: operator_accepts.get(op, 0) for op in tracked_ops},
            n_elite_reevaluations=n_elite_reevaluations,
        )

    def _reevaluate_elites(self) -> int:
        """Refresh the previous generation's elites once, replacing their scores."""
        cfg = self.config.search
        if not cfg.use_elite_reevaluation or cfg.elite_size <= 0:
            return 0
        previous_elites = list(self.population.top_k(cfg.elite_size))
        n_evaluations = 0
        for candidate in previous_elites:
            fresh = self.evaluator.reevaluate_candidate(candidate)
            n_evaluations += 1
            self._record_lineage(
                candidate, "elite_reevaluation",
                eval_label="quick_evaluation", eval_result=fresh,
            )
            self._log(
                f"  Elite re-evaluation {candidate.name}: "
                f"fresh_fitness={candidate.selection_fitness:.4f}"
            )
        self.population._sort()  # noqa: SLF001 - reevaluation changes fitness
        return n_evaluations

    # ------------------------------------------------------------------ #
    def _produce_offspring(self, operator: str, parents: list[Candidate], gen: int) -> OperatorOutcome:
        return self.operators.apply_variation(operator, parents, gen)

    def _init_operator_weights(self) -> dict[str, float]:
        weights = {op: float(DEFAULT_OPERATOR_WEIGHTS.get(op, 1.0)) for op in ALL_VARIATION_OPERATORS}
        overrides = self.config.search.operator_weights or {}
        for op, value in overrides.items():
            if op not in weights:
                continue
            try:
                weights[op] = max(0.0, float(value))
            except (TypeError, ValueError):
                continue
        return weights

    def _active_variation_operators(self) -> list[str]:
        ops = list(MUTATION_OPERATORS)
        if not self.operators.evolution_memory:
            ops = [op for op in ops if op not in MEMORY_MUTATION_OPERATORS]
        if self.config.search.use_crossover and len(self.population) >= 2:
            ops.extend(CROSSOVER_OPERATORS)

        configured = self.config.search.enabled_operators
        if configured:
            allowed = {str(op).strip() for op in configured}
            unknown = allowed.difference(ALL_VARIATION_OPERATORS)
            if unknown:
                raise ValueError(
                    "Unknown enabled_operators entries: " + ", ".join(sorted(unknown))
                )
            ops = [op for op in ops if op in allowed]

        enabled = [op for op in ops if self._base_operator_weights.get(op, 0.0) > 0.0]
        if enabled:
            return enabled
        if configured:
            raise ValueError("enabled_operators leaves no active variation operator")
        # Safety fallback: never let the operator pool become empty.
        return ["m3"]

    def _compute_operator_weights(self, gen: int) -> dict[str, float]:
        active_ops = self._active_variation_operators()
        n_gens = max(1, self.config.search.n_generations)
        progress = 1.0 if n_gens <= 1 else (gen - 1) / (n_gens - 1)

        explore_ops = {"m1", "m3", "mm3", "e1"}
        exploit_ops = {"m2", "m4", "m6", "mm1", "mm2", "e1_elite"}

        out: dict[str, float] = {}
        for op in active_ops:
            base = self._base_operator_weights.get(op, 1.0)
            schedule_factor = 1.0
            if op in explore_ops:
                schedule_factor += self.config.search.operator_schedule_explore_bias * (1.0 - progress)
            if op in exploit_ops:
                schedule_factor += self.config.search.operator_schedule_exploit_bias * progress

            out[op] = max(1e-6, base * schedule_factor)

        return out

    def _build_operator_plan(
        self,
        n_offspring: int,
        operator_weights: dict[str, float],
    ) -> list[str]:
        if n_offspring <= 0 or not operator_weights:
            return []

        plan: list[str] = []
        quota = max(0, int(self.config.search.operator_min_quota))

        if quota > 0:
            ordered = sorted(operator_weights, key=lambda op: operator_weights[op], reverse=True)
            if ordered:
                shift = self._operator_rotation % len(ordered)
                ordered = ordered[shift:] + ordered[:shift]
                self._operator_rotation += 1
            for op in ordered:
                for _ in range(quota):
                    if len(plan) >= n_offspring:
                        break
                    plan.append(op)
                if len(plan) >= n_offspring:
                    break

        while len(plan) < n_offspring:
            plan.append(self._weighted_operator_pick(operator_weights))

        return plan

    def _weighted_operator_pick(self, weights: dict[str, float]) -> str:
        total = sum(max(0.0, w) for w in weights.values())
        if total <= 0:
            return self.rng.choice(list(weights.keys()))
        target = self.rng.random() * total
        running = 0.0
        for op, w in weights.items():
            running += max(0.0, w)
            if running >= target:
                return op
        # Floating-point tail fallback.
        return next(iter(weights))

    def _tournament_pick(
        self,
        pool: list[Candidate],
        *,
        exclude_hashes: set[str] | None = None,
    ) -> Optional[Candidate]:
        exclude = exclude_hashes or set()
        filtered = [c for c in pool if c.code_hash not in exclude]
        if not filtered:
            return None
        tournament_k = max(1, int(self.config.search.parent_tournament_size))
        k = min(tournament_k, len(filtered))
        sample = self.rng.sample(filtered, k=k)
        sample.sort(key=lambda c: c.selection_fitness)
        return sample[0]

    def _random_pick(
        self,
        pool: list[Candidate],
        *,
        exclude_hashes: set[str] | None = None,
    ) -> Optional[Candidate]:
        exclude = exclude_hashes or set()
        filtered = [c for c in pool if c.code_hash not in exclude]
        if not filtered:
            return None
        return self.rng.choice(filtered)

    def _select_parents_for_operator(self, operator: str) -> list[Candidate]:
        members = self.population.members
        if not members:
            return []

        elite_n = max(1, min(self.config.search.elite_size, len(members)))
        elites = members[:elite_n]
        non_elites = members[elite_n:] or members

        if operator in MUTATION_OPERATORS:
            # All mutations are based on an elite individual.
            parent = self._tournament_pick(elites) or self._tournament_pick(members)
            return [parent] if parent is not None else []

        if len(members) < 2:
            parent = self._tournament_pick(members)
            return [parent] if parent is not None else []

        if self.config.search.use_diversity and operator == "e1":
            elite = self._tournament_pick(elites) or members[0]
            helpers = [candidate for candidate in non_elites if candidate.code_hash != elite.code_hash]
            if not helpers:
                helpers = [candidate for candidate in members if candidate.code_hash != elite.code_hash]
            if helpers:
                # Exact gap-distance ties are sufficiently rare; no explicit
                # tie-breaking rule is needed for e1.
                helper = max(helpers, key=lambda c: gap_vector_l1_distance(elite, c))
                return [elite, helper]

        if self.config.search.use_diversity and operator == "e2" and len(elites) >= 2:
            pairs: list[tuple[float, Candidate, Candidate, tuple[str, str]]] = []
            for index, parent_a in enumerate(elites):
                for parent_b in elites[index + 1:]:
                    key = tuple(sorted((parent_a.code_hash, parent_b.code_hash)))
                    pairs.append((gap_vector_l1_distance(parent_a, parent_b), parent_a, parent_b, key))
            pairs.sort(key=lambda item: item[0], reverse=True)
            top_pairs = pairs[:3]

            # Do not repeat a Top-3 pair until every Top-3 pair has been used
            # once in this generation. Within the available set, sample with
            # probability proportional to L1 gap distance.
            available = [item for item in top_pairs if item[3] not in self._e2_pairs_used]
            if not available:
                self._e2_pairs_used.clear()
                available = top_pairs
            if available:
                weights = [max(0.0, item[0]) for item in available]
                total = sum(weights)
                if total > 0.0:
                    target = self.rng.random() * total
                    running = 0.0
                    selected = available[-1]
                    for item, weight in zip(available, weights):
                        running += weight
                        if running >= target:
                            selected = item
                            break
                else:
                    selected = self.rng.choice(available)
                _, parent_a, parent_b, key = selected
                self._e2_pairs_used.add(key)
                return [parent_a, parent_b]

        # Non-diversity fallback and e1_elite: 1 elite + 1 non-elite.
        elite = self._tournament_pick(elites) or members[0]
        helper = self._tournament_pick(non_elites, exclude_hashes={elite.code_hash})
        if helper is None:
            helper = self._tournament_pick(members, exclude_hashes={elite.code_hash})
        return [elite, helper] if helper is not None else [elite]

    def _build_instance_meta(self) -> dict[str, dict]:
        """Parse instance metadata (n_jobs, n_machines, raw_content) for evaluation instances."""
        from pathlib import Path

        meta: dict[str, dict] = {}
        for inst_str in self.evaluator.quick_spec.instances:
            inst_path = Path(inst_str)
            stem = inst_path.stem
            info: dict = {}
            try:
                content = inst_path.read_text(encoding="utf-8")
                first_line = content.splitlines()[0].strip()
                parts = first_line.split()
                if len(parts) >= 2:
                    info["n_jobs"] = int(parts[0])
                    info["n_machines"] = int(parts[1])
                info["raw_content"] = content.strip()
            except Exception:
                pass
            meta[stem] = info
        return meta

    def _should_run_analysis(self, gen: int) -> bool:
        """Check whether the fused evaluation-analysis-memory pass should run."""
        interval = self.config.search.analysis_interval
        if interval <= 0 or not self.config.search.use_evolution_memory:
            return False
        if gen == self.config.search.n_generations:
            return False  # final evaluation pass is separate
        return gen % interval == 0

    def _analysis_pass(self, gen: int) -> None:
        """Force-evaluate elites/champions and distil evidence into memory."""
        self._log(f"\n=== Analysis-memory pass (gen {gen}) ===")

        # 1. Collect candidates to validate: elites + a bounded set of true
        # instance champions. This evidence selection is independent of the
        # survival-protection switch, but uses the same definition and cap.
        elites = self.population.top_k(self.config.search.elite_size)
        elite_hashes = {elite.code_hash for elite in elites}
        champion_limit = instance_champion_limit(
            self.config.search.population_size,
            self.config.search.elite_size,
        )
        champions = select_instance_champions(
            self.population.members,
            exclude_hashes=elite_hashes,
            limit=champion_limit,
        )
        to_validate = elites + champions
        candidate_roles = {
            **{candidate.code_hash: "elite" for candidate in elites},
            **{candidate.code_hash: "instance champion" for candidate in champions},
        }
        self._log(
            f"  Evaluating {len(elites)} elites + {len(champions)} instance champions "
            f"(champion cap={champion_limit})"
        )

        # 2. Run a real evaluation on all of them. ``force=True`` deliberately
        # bypasses the disk cache at every analysis interval.
        for c in to_validate:
            ev = self.evaluator.evaluate_candidate(c, mode="evaluation", force=True)
            self._log(
                f"  evaluated {c.name}: fitness={ev.fitness:.4f} gap={self._format_gap(ev)}"
            )
            self._record_lineage(c, "analysis_evaluation", eval_label="evaluation", eval_result=ev)

        # 3. Analyse the full-evaluation evidence and replace cumulative memory.
        # This pass never creates offspring or changes population membership.
        if to_validate:
            try:
                memory = self.operators.summarize_memory(
                    to_validate,
                    gen,
                    candidate_roles=candidate_roles,
                )
            except Exception as exc:  # noqa: BLE001 - analysis can continue with old memory
                self._log(f"  Memory update failed; keeping previous memory: {exc!r}")
            else:
                if memory:
                    self.operators.set_evolution_memory(memory)
                    record = {
                        "generation": gen,
                        "created_at": now_iso(),
                        "candidate_names": [c.name for c in to_validate],
                        "candidate_hashes": [c.code_hash for c in to_validate],
                        "memory": memory,
                    }
                    write_json(self._memory_path, record)
                    write_json(self.experiment_dir / f"gen_{gen:03d}" / "memory.json", record)
                    append_jsonl(self._memory_history_path, record)
                    self._log(f"  Updated cumulative evolution memory ({len(memory)} chars)")
                else:
                    self._log("  Memory update returned empty text; keeping previous memory")
        self._log("  Analysis-memory pass done; population unchanged")

    def _compute_instance_rankings(self) -> None:
        """Rank population members per instance by per-instance fitness.

        Stores a ``{instance_name: rank}`` dict on each candidate (1-based,
        rank 1 = best).  Used for prompt enrichment and instance-champion
        labelling.
        """
        members = self.population.members
        for c in members:
            c.instance_ranks = {}
        if not members:
            return

        # instance_name -> [(fitness, candidate), ...]
        per_instance: dict[str, list[tuple[float, Candidate]]] = {}
        for c in members:
            ev = c.quick_eval
            if ev is None or not ev.instance_results:
                continue
            for r in ev.instance_results:
                per_instance.setdefault(r.instance, []).append((r.fitness, c))

        for inst, entries in per_instance.items():
            entries.sort(key=lambda t: t[0])  # lower fitness = better = rank 1
            for rank, (_, c) in enumerate(entries, 1):
                c.instance_ranks[inst] = rank

    def _try_repair(
        self,
        broken: Candidate,
        ev_result,
        parent: Candidate,
        gen: int,
        *,
        require_full_eval: bool = False,
    ) -> Optional[Candidate]:
        attempts = self.config.search.repair_attempts
        current = broken
        for _ in range(attempts):
            outcome = self.operators.repair(
                broken=current,
                error_log=ev_result.repair_log,
                parent=parent,
                generation=gen,
            )
            if outcome.candidate is None:
                continue
            new_cand = outcome.candidate
            ev_new = self.evaluator.evaluate_candidate(new_cand, mode="quick_evaluation")
            self._record_lineage(new_cand, "repair", outcome=outcome, eval_label="quick_evaluation", eval_result=ev_new)
            if (ev_new.compile_ok and ev_new.fitness < 1e5
                    and (not require_full_eval or ev_new.n_successful == ev_new.n_instances)):
                return new_cand
            current = new_cand
            ev_result = ev_new
        return None

    def _reflect(self, candidate: Candidate, gen: int) -> Optional[Candidate]:
        elite = self.population.best()
        if elite is None:
            return None
        outcome = self.operators.reflect(candidate, elite, gen)
        if outcome.candidate is None:
            return None
        new_cand = outcome.candidate
        ev = self.evaluator.evaluate_candidate(new_cand, mode="quick_evaluation")
        self._record_lineage(new_cand, "reflection", outcome=outcome, eval_label="quick_evaluation", eval_result=ev)
        if ev.compile_ok and ev.fitness < candidate.selection_fitness:
            return new_cand
        return None

    # ------------------------------------------------------------------ #
    def _evaluation_pass(self) -> None:
        self._log("\n=== Evaluation pass on elites ===")
        elites = self._top_non_seed_quick_candidates(self.config.search.elite_size)
        for elite in elites:
            ev = self.evaluator.evaluate_candidate(elite, mode="evaluation")
            self._log(
                f"  elite {elite.name}: evaluation fitness={ev.fitness:.4f} "
                f"gap={self._format_gap(ev)}"
            )
            self._record_lineage(elite, "evaluation", eval_label="evaluation", eval_result=ev)
        # Keep population ordering on quick_evaluation fitness; evaluation is only used
        # for reporting, analysis prompts, and final selection.
        self.population._sort()  # noqa: SLF001 - intentional internal call

    def _validate_seeds(self) -> None:
        import csv

        from .seeds import load_seed

        self._log("\n=== Baseline evaluation pass ===")
        seeds_dir = ensure_dir(self.config.seeds_results_dir)
        baselines = list(self.config.seed_neighbors)
        time_limit = max(1, int(self.config.evaluation.evaluation_time_limit))
        expected_instances = {Path(p).stem for p in self.evaluator.evaluation_spec.instances}
        for seed_name in baselines:
            result_path = seeds_dir / f"{seed_name}.csv"
            if result_path.exists():
                cached = self._read_seed_evaluation_csv(result_path, time_limit)
                if cached is not None and cached["instances"] == expected_instances:
                    fitness = cached["fitness"]
                    gap_repr = f"{cached['gap']:.6f}%" if cached["gap"] is not None else "None"
                    self._log(
                        f"  {seed_name}: fitness={fitness:.4f} gap={gap_repr} -> {result_path}"
                    )
                    continue
                self._log(f"  {seed_name}: ignoring stale/empty seed CSV -> {result_path}")
            seed_candidate = load_seed(seed_name, self.config.seeds_dir)
            ev = self.evaluator.evaluate_candidate(seed_candidate, mode="evaluation")
            with result_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["instance", "lower_bound", "makespan", "gap_pct", "best_time", "iterations", "timed_out", "crashed"])
                for r in ev.instance_results:
                    writer.writerow([
                        r.instance,
                        r.lower_bound,
                        r.makespan,
                        f"{r.gap_pct:.4f}" if r.gap_pct is not None else "",
                        r.best_time,
                        r.iterations,
                        r.timed_out,
                        r.crashed,
                    ])
            self._log(
                f"  {seed_name}: fitness={ev.fitness:.4f} gap={self._format_gap(ev)} -> {result_path}"
            )

    def _read_seed_evaluation_csv(self, result_path: Path, time_limit: int) -> dict | None:
        import csv

        fitness_values: list[float] = []
        gap_values: list[float] = []
        instances: set[str] = set()
        with result_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                instance = (row.get("instance") or "").strip()
                makespan_raw = (row.get("makespan") or "").strip()
                best_time_raw = (row.get("best_time") or "").strip()
                gap_raw = (row.get("gap_pct") or "").strip()
                if not instance or not makespan_raw:
                    continue
                try:
                    makespan = int(makespan_raw)
                except ValueError:
                    continue
                best_time = 0.0
                if best_time_raw:
                    try:
                        best_time = float(best_time_raw)
                    except ValueError:
                        best_time = 0.0
                lower_bound_raw = (row.get("lower_bound") or "").strip()
                try:
                    lower_bound = int(lower_bound_raw) if lower_bound_raw else None
                except ValueError:
                    lower_bound = None
                objective = float(makespan - lower_bound) if lower_bound is not None else float(makespan)
                fitness_values.append(objective + best_time / time_limit)
                instances.add(instance)
                if gap_raw:
                    try:
                        gap_values.append(float(gap_raw))
                    except ValueError:
                        pass
        if not fitness_values:
            return None
        return {
            "fitness": sum(fitness_values) / len(fitness_values),
            "gap": (sum(gap_values) / len(gap_values)) if gap_values else None,
            "instances": instances,
        }

    @staticmethod
    def _format_gap(ev) -> str:
        if ev.mean_gap_pct is not None:
            return f"{ev.mean_gap_pct}%"
        if not ev.compile_ok:
            return "None (compile failed)"
        if ev.n_successful == 0:
            return f"None (0/{ev.n_instances} successful)"
        return "None"

    # ------------------------------------------------------------------ #
    def _snapshot(self, gen: int, stats: GenerationStats) -> None:
        snapshot_dir = self.experiment_dir / f"gen_{gen:03d}"
        ensure_dir(snapshot_dir)
        write_json(
            snapshot_dir / "population.json",
            {
                "generation": gen,
                "stats": stats.__dict__,
                "members": self.population.to_dict_list(),
                "evaluation_seed_rng_state": self.evaluator.get_seed_rng_state(),
                "ts": now_iso(),
            },
        )
        for c in self.population.members:
            c.write_code(snapshot_dir / "code")
        append_jsonl(self._stats_path, stats.__dict__)

    def _final_snapshot(self) -> None:
        final_dir = ensure_dir(self.experiment_dir / "final")
        evaluated = self._top_evaluated_finalists(self.config.search.elite_size)
        best = evaluated[0] if evaluated else None
        if best is None:
            self._log("No non-seed evaluated elite found; skipping final snapshot.")
            return

        (final_dir / "best.cpp").write_text(best.code_text, encoding="utf-8")
        write_json(
            final_dir / "best.json",
            {
                "best_candidate": best.to_dict(),
                "ts": now_iso(),
                "experiment_name": self.config.experiment_name,
                "elites": [c.to_dict() for c in evaluated],
            },
        )
        from .utils import patch_source
        patched = patch_source(best.code_text, source_file=self.config.source_file)
        (final_dir / f"{self.config.problem}_best.cpp").write_text(patched, encoding="utf-8")
        self._log(f"\nBest candidate written to {final_dir}/best.cpp")

    def _run_evolution_final_validation(self) -> None:
        top_candidates = self._top_non_seed_candidates(3)
        if not top_candidates:
            self._log("No non-seed candidates found; skipping top3 final validation.")
            return

        validation_config = self._evolution_final_validation_config()
        time_limit = validation_config.final_test.time_limit
        n_runs = validation_config.final_test.runs_per_instance
        suffix = f"{time_limit}s"
        instances = discover_evaluation_instances(validation_config)
        if not instances:
            raise RuntimeError(
                f"No evaluation instances found in {validation_config.evaluation_file}"
            )
        expected = {self._final_instance_key(dataset, path) for dataset, path in instances}

        validation_dir = ensure_dir(self.experiment_dir / f"validation_{time_limit}s_{n_runs}runs")
        seed_dir = ensure_dir(self.experiment_dir / f"fixed_seeds_{time_limit}s_{n_runs}runs")

        self._log(
            f"\n=== Top3 final validation ({time_limit}s x {n_runs} runs, "
            f"{len(instances)} evaluation instances) ==="
        )
        self._log(f"  top3 outputs: {validation_dir}")
        self._log(f"  fixed seed cache: {seed_dir}")

        summary_paths: dict[str, Path] = {}
        metadata_rows: list[dict[str, object]] = []
        for rank, candidate in enumerate(top_candidates, start=1):
            algo = f"top{rank}"
            summary_path = validation_dir / f"{algo}-{suffix}-summary.csv"
            runs_path = validation_dir / f"{algo}-{suffix}-runs.jsonl"
            if self._final_summary_complete(summary_path, runs_path, expected, n_runs):
                self._log(f"  {algo}: using cached validation -> {summary_path}")
                candidate.write_code(validation_dir)
            else:
                self._log(f"  {algo}: evaluating {candidate.name}")
                run_algorithm_on_instances(
                    validation_config,
                    candidate,
                    algo,
                    instances,
                    validation_dir,
                )
            summary_paths[algo] = summary_path
            metadata_rows.append(
                {
                    "rank": rank,
                    "algo": algo,
                    "candidate_name": candidate.name,
                    "origin": candidate.origin,
                    "generation": candidate.generation,
                    "code_hash": candidate.code_hash,
                    "selection_fitness": candidate.selection_fitness,
                    "evaluation_fitness": (
                        candidate.evaluation_fitness
                        if candidate.evaluation_fitness != float("inf")
                        else ""
                    ),
                    "summary_csv": str(summary_path),
                    "runs_jsonl": str(runs_path),
                }
            )

        self._write_top_candidate_metadata(validation_dir / "top3_candidates.csv", metadata_rows)

        for seed_name in self.config.seed_neighbors:
            algo = seed_name.removeprefix("seed_")
            summary_path = seed_dir / f"{algo}-{suffix}-summary.csv"
            runs_path = seed_dir / f"{algo}-{suffix}-runs.jsonl"
            if self._final_summary_complete(summary_path, runs_path, expected, n_runs):
                self._log(f"  {algo}: using fixed seed cache -> {summary_path}")
            else:
                self._log(f"  {algo}: fixed seed cache missing; evaluating")
                seed_candidate = load_seed(algo, self.config.seeds_dir)
                run_algorithm_on_instances(
                    validation_config,
                    seed_candidate,
                    algo,
                    instances,
                    seed_dir,
                )
            summary_paths[algo] = summary_path

        for rank in range(1, len(top_candidates) + 1):
            algo = f"top{rank}"
            mean_best_gap, mean_avg_gap = self._overall_validation_gaps(summary_paths[algo])
            self._log(
                f"  {algo}: mean_best_gap={self._format_validation_gap(mean_best_gap)}, "
                f"mean_avg_gap={self._format_validation_gap(mean_avg_gap)}"
            )

        compare_path = self.experiment_dir / f"{self.config.experiment_name}_compare.csv"
        self._write_evolution_compare_csv(compare_path, summary_paths, instances)
        self._log(f"  Comparison table written to {compare_path}")

    def _top_non_seed_candidates(self, k: int) -> list[Candidate]:
        return self._top_evaluated_finalists(k)

    def _top_non_seed_quick_candidates(self, k: int) -> list[Candidate]:
        candidates = [
            candidate
            for candidate in self.population.members
            if candidate.origin != "seed" and not candidate.name.startswith("seed_")
        ]
        candidates.sort(key=lambda c: (c.selection_fitness, c.code_hash))
        return candidates[:k]

    def _top_evaluated_finalists(self, k: int) -> list[Candidate]:
        candidates = [
            candidate
            for candidate in self._top_non_seed_quick_candidates(self.config.search.elite_size)
            if candidate.evaluation_eval is not None
        ]
        candidates.sort(key=lambda c: (c.evaluation_fitness, c.code_hash))
        return candidates[:k]

    def _evolution_final_validation_config(self) -> FrameworkConfig:
        validation_config = copy.deepcopy(self.config)
        validation_config.final_test.time_limit = max(
            1,
            int(self.config.evaluation.evaluation_time_limit),
        )
        validation_config.final_test.seed = int(self.config.final_test.seed)
        validation_config.final_test.runs_per_instance = 5
        validation_config.final_test.run_workers = max(
            1,
            int(self.config.evaluation.instance_workers),
        )
        validation_config.final_test.extra_subprocess_buffer = max(
            1,
            int(self.config.evaluation.extra_subprocess_buffer),
        )
        validation_config.final_test.algorithms = []
        return validation_config

    @staticmethod
    def _final_instance_key(dataset: str, path: Path) -> str:
        return f"{dataset}-{path.stem}" if dataset else path.stem

    def _final_summary_complete(
        self,
        summary_path: Path,
        runs_path: Path,
        expected_instances: set[str],
        runs_per_instance: int,
    ) -> bool:
        if not summary_path.exists() or not runs_path.exists():
            return False
        rows = self._read_final_summary(summary_path)
        if set(rows) != expected_instances:
            return False
        expected_runs = len(expected_instances) * max(1, int(runs_per_instance))
        try:
            actual_runs = sum(
                1
                for line in runs_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        except OSError:
            return False
        return actual_runs >= expected_runs

    def _read_final_summary(self, summary_path: Path) -> dict[str, dict[str, str]]:
        rows: dict[str, dict[str, str]] = {}
        if not summary_path.exists():
            return rows
        with summary_path.open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                dataset = (row.get("dataset") or "").strip()
                instance = (row.get("instance") or "").strip()
                if not instance:
                    continue
                key = f"{dataset}-{instance}" if dataset else instance
                rows[key] = row
        return rows

    def _write_top_candidate_metadata(
        self,
        path: Path,
        rows: list[dict[str, object]],
    ) -> None:
        fieldnames = [
            "rank",
            "algo",
            "candidate_name",
            "origin",
            "generation",
            "code_hash",
            "selection_fitness",
            "evaluation_fitness",
            "summary_csv",
            "runs_jsonl",
        ]
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                writer.writerow({k: self._csv_cell(row.get(k)) for k in fieldnames})

    def _write_evolution_compare_csv(
        self,
        path: Path,
        summary_paths: dict[str, Path],
        instances: list[tuple[str, Path]],
    ) -> None:
        summaries = {
            algo: self._read_final_summary(summary_path)
            for algo, summary_path in summary_paths.items()
        }
        metrics = [
            ("best", "best_makespan"),
            ("avg", "avg_makespan"),
            ("best_gap", "best_gap_pct"),
            ("mean_gap", "avg_gap_pct"),
        ]
        fieldnames = ["instance", "lower_bound"]
        for algo in summary_paths:
            for suffix, _ in metrics:
                fieldnames.append(f"{algo}_{suffix}")

        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerow(
                self._average_compare_row(fieldnames, summaries, summary_paths, metrics)
            )
            for dataset, inst_path in instances:
                key = self._final_instance_key(dataset, inst_path)
                row: dict[str, object] = {
                    "instance": key,
                    "lower_bound": self._compare_lower_bound(summaries, key),
                }
                for algo in summary_paths:
                    source = summaries.get(algo, {}).get(key, {})
                    for suffix, source_field in metrics:
                        row[f"{algo}_{suffix}"] = source.get(source_field, "")
                writer.writerow({k: self._csv_cell(row.get(k)) for k in fieldnames})

    def _overall_validation_gaps(self, summary_path: Path) -> tuple[float | None, float | None]:
        rows = list(self._read_final_summary(summary_path).values())
        return (
            self._mean_float(row.get("best_gap_pct", "") for row in rows),
            self._mean_float(row.get("avg_gap_pct", "") for row in rows),
        )

    @staticmethod
    def _format_validation_gap(value: float | None) -> str:
        return f"{value:.6f}%" if value is not None else "n/a"

    def _average_compare_row(
        self,
        fieldnames: list[str],
        summaries: dict[str, dict[str, dict[str, str]]],
        summary_paths: dict[str, Path],
        metrics: list[tuple[str, str]],
    ) -> dict[str, object]:
        row: dict[str, object] = {"instance": "Average", "lower_bound": ""}
        for algo in summary_paths:
            rows = list(summaries.get(algo, {}).values())
            for suffix, source_field in metrics:
                row[f"{algo}_{suffix}"] = self._mean_float(
                    source.get(source_field, "") for source in rows
                )
        return {k: self._csv_cell(row.get(k)) for k in fieldnames}

    @staticmethod
    def _compare_lower_bound(
        summaries: dict[str, dict[str, dict[str, str]]],
        key: str,
    ) -> str:
        for rows in summaries.values():
            value = rows.get(key, {}).get("lower_bound", "")
            if value != "":
                return value
        return ""

    @staticmethod
    def _mean_float(values) -> float | None:
        out: list[float] = []
        for value in values:
            if value is None or value == "":
                continue
            try:
                out.append(float(value))
            except (TypeError, ValueError):
                continue
        return sum(out) / len(out) if out else None

    @staticmethod
    def _csv_cell(value: object) -> object:
        if value is None:
            return ""
        if isinstance(value, float):
            return f"{value:.6f}"
        return value

    # ------------------------------------------------------------------ #
    def _record_lineage(
        self,
        candidate: Candidate,
        kind: str,
        *,
        outcome: Optional[OperatorOutcome] = None,
        eval_label: str = "",
        eval_result=None,
    ) -> None:
        record = {
            "ts": now_iso(),
            "kind": kind,
            "name": candidate.name,
            "origin": candidate.origin,
            "parents": candidate.parents,
            "generation": candidate.generation,
            "code_hash": candidate.code_hash,
            "fitness": (
                candidate.selection_fitness
                if candidate.selection_fitness != float("inf")
                else None
            ),
            "selection_fitness": (
                candidate.selection_fitness
                if candidate.selection_fitness != float("inf")
                else None
            ),
            "evaluation_fitness": (
                candidate.evaluation_fitness
                if candidate.evaluation_fitness != float("inf")
                else None
            ),
            "eval_label": eval_label,
            "eval_summary": (eval_result.to_dict() if eval_result is not None else None),
            "operator": outcome.operator if outcome is not None else "",
            "operator_error": outcome.error if outcome is not None else "",
        }
        append_jsonl(self._lineage_path, record)

    def _best_fitness(self) -> float:
        best = self.population.best()
        return best.selection_fitness if best is not None else float("inf")

    def _log_population_ranking(self, gen: int) -> None:
        self._log(f"  Ranking gen {gen}:")
        for rank, cand in enumerate(self.population.members, 1):
            tag = f"[{cand.name}]" if cand.origin == "seed" else cand.name
            ev = cand.quick_eval
            if ev is not None:
                gap = f"{ev.mean_gap_pct:.4f}%" if ev.mean_gap_pct is not None else "n/a"
                self._log(
                    f"    #{rank} {tag:<25}  quick={cand.selection_fitness:.4f}  "
                    f"success={ev.n_successful}/{ev.n_instances}  gap={gap}"
                )
            else:
                self._log(f"    #{rank} {tag:<25}  quick={cand.selection_fitness:.4f}")

    def _log(self, msg: str) -> None:
        from datetime import datetime

        ts = datetime.now().strftime("%m-%d %H:%M")
        print(f"[{ts}] {msg}", flush=True)
        append_jsonl(self.experiment_dir / "log.jsonl", {"ts": now_iso(), "msg": msg})
