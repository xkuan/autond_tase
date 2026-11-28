"""Compile + run candidate solver code.

The evaluator owns:
- a ``Builder`` instance for cross-platform compilation
- an optional JSON-on-disk cache keyed by the patched source hash + run config
- two evaluation modes (quick_evaluation / evaluation) used by the search loop

It deliberately mirrors the same compile flags / run protocol that
``prob.py`` uses (g++ -O2 -std=c++17, ``./bin <inst> <LB> <time> <seed>``)
so that fitness numbers are comparable across the framework and the
existing standalone pipeline.
"""

from __future__ import annotations

import math
import platform
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .bks import load_bounds, lookup_lower_bound
from .builder import Builder, CompileResult, run_solver
from .candidate import Candidate, EvaluationResult, InstanceResult
from .config import EvaluationConfig, FrameworkConfig
from .utils import (
    ensure_dir,
    list_instance_files,
    load_evaluation_instance_files,
    patch_source,
    read_json,
    sha256_text,
    write_json,
)


# ---------------------------------------------------------------------------- #
@dataclass(frozen=True)
class EvalSpec:
    """Reproducible description of one evaluation pass."""

    instances: tuple[str, ...]
    time_limit: int
    seed: int
    label: str
    runs_per_instance: int = 1
    instance_seed_vectors: tuple[tuple[int, ...], ...] = ()

    @property
    def seeds(self) -> tuple[int, ...]:
        n_runs = max(1, int(self.runs_per_instance))
        return tuple(self.seed + offset for offset in range(n_runs))

    def seeds_for_instance(self, index: int) -> tuple[int, ...]:
        if self.instance_seed_vectors:
            return self.instance_seed_vectors[index]
        return self.seeds

    def with_instance_seed_vectors(
        self,
        instance_seed_vectors: tuple[tuple[int, ...], ...],
    ) -> "EvalSpec":
        return EvalSpec(
            instances=self.instances,
            time_limit=self.time_limit,
            seed=self.seed,
            label=self.label,
            runs_per_instance=self.runs_per_instance,
            instance_seed_vectors=instance_seed_vectors,
        )

    @property
    def signature(self) -> str:
        joined = "|".join(self.instances)
        if self.instance_seed_vectors:
            seed_part = "|".join(",".join(str(seed) for seed in seeds) for seeds in self.instance_seed_vectors)
        else:
            seed_part = str(self.seed)
        return sha256_text(
            f"{self.label}|{self.time_limit}|{seed_part}|{self.runs_per_instance}|{joined}"
        )[:20]


# ---------------------------------------------------------------------------- #
class Evaluator:
    """Compile + run candidates, optionally using a disk cache."""

    def __init__(self, config: FrameworkConfig) -> None:
        self.config = config
        self.builder = Builder(config.compiler, ensure_dir(config.build_cache_dir))
        self.cache_dir = (
            ensure_dir(config.eval_cache_dir)
            if config.evaluation.enable_disk_cache
            else None
        )
        self.quick_evaluation_pool = self._collect_evaluation_pool(config.quick_evaluation_file)
        self.evaluation_pool = self._collect_evaluation_pool(config.evaluation_file)
        self._source_hash = self._load_source_hash()
        self._lower_bounds, _ = load_bounds(config.bounds_file)
        self.quick_evaluation_spec = self._build_eval_spec("quick_evaluation", config.evaluation)
        self.evaluation_spec = self._build_eval_spec("evaluation", config.evaluation)
        self.quick_spec = self.quick_evaluation_spec
        self._seed_rng = random.Random(self._seed_rng_seed())

    # ------------------------------------------------------------------ #
    @staticmethod
    def _collect_pool(directory: Path, pattern: str = "*.fjs") -> list[Path]:
        return list_instance_files(directory, pattern)

    def _collect_evaluation_pool(self, evaluation_instances_file: Path) -> list[Path]:
        return load_evaluation_instance_files(self.config.problem_dir, evaluation_instances_file)

    def _load_source_hash(self) -> str:
        try:
            return sha256_text(Path(self.config.source_file).read_text(encoding="utf-8"))
        except Exception:
            return "missing-source"

    def _build_eval_spec(self, mode: str, eval_cfg: EvaluationConfig) -> EvalSpec:
        mode = self._normalize_mode(mode)
        if mode == "quick_evaluation":
            pool = self.quick_evaluation_pool
            time_limit = eval_cfg.quick_evaluation_time_limit
            seed = eval_cfg.quick_evaluation_seed
            runs_per_instance = max(1, int(eval_cfg.quick_runs_per_instance))
        elif mode == "evaluation":
            pool = self.evaluation_pool
            time_limit = eval_cfg.evaluation_time_limit
            seed = eval_cfg.evaluation_seed
            runs_per_instance = 1
        else:
            raise ValueError(f"Unknown eval mode: {mode}")

        return EvalSpec(
            instances=tuple(str(p) for p in pool),
            time_limit=time_limit,
            seed=seed,
            label=mode,
            runs_per_instance=runs_per_instance,
        )

    def _seed_rng_seed(self) -> int:
        text = "|".join(
            [
                self.config.problem,
                str(self.config.evaluation.quick_evaluation_seed),
                str(self.config.evaluation.evaluation_seed),
            ]
        )
        return int(sha256_text(text)[:16], 16)

    def _with_fresh_instance_seeds(self, spec: EvalSpec) -> EvalSpec:
        if spec.instance_seed_vectors:
            return spec
        n_runs = max(1, int(spec.runs_per_instance))
        vectors = tuple(
            tuple(self._seed_rng.randint(1, 2_147_483_647) for _ in range(n_runs))
            for _ in spec.instances
        )
        return spec.with_instance_seed_vectors(vectors)

    def get_seed_rng_state(self) -> tuple:
        """Checkpoint the seed stream so resumed confirmations use unseen seeds."""
        return self._seed_rng.getstate()

    def restore_seed_rng_state(self, state: list | tuple | None) -> None:
        if state is None:
            # Legacy snapshots lack the seed stream. Do not restart its old,
            # deterministic sequence and count repeated observations as fresh.
            self._seed_rng.seed(random.SystemRandom().getrandbits(128))
        else:
            self._seed_rng.setstate((state[0], tuple(state[1]), state[2]))

    @staticmethod
    def _normalize_mode(mode: str) -> str:
        aliases = {
            "quick_evaluation": "quick_evaluation",
            "evaluation": "evaluation",
        }
        try:
            return aliases[mode]
        except KeyError as exc:
            raise ValueError(f"Unknown eval mode: {mode}") from exc

    # ------------------------------------------------------------------ #
    def evaluate_candidate(
        self,
        candidate: Candidate,
        mode: str = "quick_evaluation",
        force: bool = False,
    ) -> EvaluationResult:
        mode = self._normalize_mode(mode)
        spec = self.quick_evaluation_spec if mode == "quick_evaluation" else self.evaluation_spec
        result = self.evaluate_code(candidate.code_text, spec, force=force)
        if mode == "quick_evaluation":
            candidate.quick_eval = result
            candidate.quick_eval_history = [result]
        else:
            candidate.evaluation_eval = result
        return result

    def reevaluate_candidate(self, candidate: Candidate) -> EvaluationResult:
        """Replace the quick score with one fresh pass; history is audit-only."""
        history = list(candidate.quick_eval_history)
        if not history and candidate.quick_eval is not None:
            history.append(candidate.quick_eval)
        fresh = self.evaluate_code(candidate.code_text, self.quick_evaluation_spec, force=True)
        history.append(fresh)
        candidate.quick_eval_history = history
        candidate.quick_eval = fresh
        return fresh

    def evaluate_candidate_diversity(
        self,
        candidate: Candidate,
        seeds: list[int],
    ) -> None:
        """Run quick-like evals with extra seeds for multi-seed behavior vectors.

        Results are appended to ``candidate.diversity_evals``.  Skips seeds
        that already have cached results on the candidate.  The compiled
        binary is reused from the build cache so no recompilation occurs.
        """
        if candidate.diversity_evals:
            return  # already computed
        for seed in seeds:
            spec = EvalSpec(
                instances=self.quick_spec.instances,
                time_limit=self.quick_spec.time_limit,
                seed=seed,
                label=f"diversity_{seed}",
                runs_per_instance=1,
            )
            result = self.evaluate_code(candidate.code_text, spec)
            candidate.diversity_evals.append(result)

    def evaluate_code(
        self,
        code_text: str,
        spec: EvalSpec,
        force: bool = False,
    ) -> EvaluationResult:
        spec = self._with_fresh_instance_seeds(spec)
        cache_path = None
        if self.cache_dir is not None:
            cache_key = self._cache_key(code_text, spec)
            cache_path = self.cache_dir / f"{cache_key}.json"

        if cache_path is not None and not force and cache_path.exists():
            try:
                cached = read_json(cache_path)
                return self._load_cached(cached)
            except Exception:
                # Corrupt cache file -> regenerate.
                cache_path.unlink(missing_ok=True)

        start = time.time()
        patched = patch_source(code_text, source_file=self.config.source_file)
        compile_result = self.builder.compile_text(patched)

        if not compile_result.ok or compile_result.binary_path is None:
            result = EvaluationResult(
                fitness=1e6,
                instance_results=[],
                n_instances=len(spec.instances),
                n_successful=0,
                n_crashed=len(spec.instances),
                n_timed_out=0,
                total_iterations=0,
                mean_gap_pct=None,
                cache_hit=False,
                compile_ok=False,
                compile_log=(compile_result.stderr + "\n" + compile_result.stdout)[:4000],
                eval_seconds=time.time() - start,
                config_signature=spec.signature,
            )
            if cache_path is not None:
                self._persist_cache(cache_path, code_text, spec, result)
            return result

        instance_paths = [Path(inst_str) for inst_str in spec.instances]
        instance_results: list[InstanceResult] = []
        missing_results: dict[int, InstanceResult] = {}
        runnable: list[tuple[int, Path, int]] = []

        for idx, inst_path in enumerate(instance_paths):
            if not inst_path.exists():
                missing_results[idx] = InstanceResult(
                    instance=inst_path.stem,
                    lower_bound=None,
                    makespan=None,
                    best_time=None,
                    iterations=None,
                    fitness=1e5,
                    crashed=True,
                    raw_stdout="(missing instance file)",
                )
                continue
            for seed in spec.seeds_for_instance(idx):
                runnable.append((idx, inst_path, seed))

        run_results: dict[int, list[InstanceResult]] = {}
        n_workers = min(
            max(1, int(self.config.evaluation.instance_workers)),
            len(runnable),
        )
        if n_workers > 1:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futures = {
                    pool.submit(
                        self._run_one_instance,
                        compile_result.binary_path,
                        inst_path,
                        spec,
                        seed,
                    ): (idx, seed)
                    for idx, inst_path, seed in runnable
                }
                for future, (idx, _seed) in futures.items():
                    run_results.setdefault(idx, []).append(future.result())
        else:
            for idx, inst_path, seed in runnable:
                run_results.setdefault(idx, []).append(
                    self._run_one_instance(
                        compile_result.binary_path,
                        inst_path,
                        spec,
                        seed,
                    )
                )

        for idx in range(len(instance_paths)):
            if idx in missing_results:
                instance_results.append(missing_results[idx])
            else:
                instance_results.append(self._aggregate_instance_runs(run_results[idx]))
        result = self._aggregate(instance_results, spec, start, compile_log=compile_result.stderr)
        if cache_path is not None:
            self._persist_cache(cache_path, code_text, spec, result)
        return result

    # ------------------------------------------------------------------ #
    def _run_one_instance(
        self, binary_path: Path, inst_path: Path, spec: EvalSpec, seed: int
    ) -> InstanceResult:
        lb = lookup_lower_bound(inst_path, self._lower_bounds)
        cmd = [
            str(binary_path),
            str(inst_path),
            str(lb if lb is not None else 0),
            str(spec.time_limit),
            str(seed),
        ]
        try:
            proc, timeout = run_solver(
                cmd,
                time_limit=spec.time_limit,
                env=self.builder.env_for_run(),
                cwd=self.config.base_dir,
            )
        except FileNotFoundError as exc:
            return InstanceResult(
                instance=inst_path.stem,
                lower_bound=lb,
                makespan=None,
                best_time=None,
                iterations=None,
                fitness=1e5,
                crashed=True,
                raw_stdout=str(exc),
            )

        if proc.returncode != 0:
            return InstanceResult(
                instance=inst_path.stem,
                lower_bound=lb,
                makespan=None,
                best_time=None,
                iterations=None,
                fitness=1e5,
                crashed=timeout is None,
                timed_out=timeout is not None,
                raw_stdout=timeout or ((proc.stdout or "") + (proc.stderr or "")),
            )

        parsed = self._parse_solver_output(proc.stdout, inst_path)
        if parsed is None:
            return InstanceResult(
                instance=inst_path.stem,
                lower_bound=lb,
                makespan=None,
                best_time=None,
                iterations=None,
                fitness=1e5,
                crashed=True,
                raw_stdout=proc.stdout,
            )
        makespan, besttime, iterations, feasible = parsed
        if not feasible:
            return InstanceResult(
                instance=inst_path.stem,
                lower_bound=lb,
                makespan=None,
                best_time=None,
                iterations=None,
                fitness=1e5,
                crashed=True,
                raw_stdout=proc.stdout.strip(),
            )
        objective = float(makespan - lb) if lb is not None else float(makespan)
        fitness = objective + besttime / max(1, spec.time_limit)
        if not math.isfinite(fitness):
            return InstanceResult(
                instance=inst_path.stem,
                lower_bound=lb,
                makespan=None,
                best_time=None,
                iterations=None,
                fitness=1e5,
                crashed=True,
                raw_stdout=proc.stdout.strip(),
            )
        return InstanceResult(
            instance=inst_path.stem,
            lower_bound=lb,
            makespan=int(makespan),
            best_time=float(besttime),
            iterations=int(iterations),
            fitness=fitness,
            raw_stdout=proc.stdout.strip(),
        )

    @staticmethod
    def _aggregate_instance_runs(results: list[InstanceResult]) -> InstanceResult:
        if not results:
            return InstanceResult(
                instance="unknown",
                lower_bound=None,
                makespan=None,
                best_time=None,
                iterations=None,
                fitness=1e5,
                crashed=True,
                raw_stdout="(no runs)",
            )
        if len(results) == 1:
            return results[0]

        successful = [r for r in results if not r.crashed and not r.timed_out]
        lower_bound = next((r.lower_bound for r in results if r.lower_bound is not None), None)
        makespans = [r.makespan for r in successful if r.makespan is not None]
        best_times = [r.best_time for r in successful if r.best_time is not None]
        iterations = [r.iterations for r in successful if r.iterations is not None]

        return InstanceResult(
            instance=results[0].instance,
            lower_bound=lower_bound,
            makespan=round(sum(makespans) / len(makespans)) if makespans else None,
            best_time=sum(best_times) / len(best_times) if best_times else None,
            iterations=round(sum(iterations) / len(iterations)) if iterations else None,
            fitness=sum(r.fitness for r in results) / len(results),
            # These flags record whether ANY repetition failed. Both may be
            # true; the instance succeeds only if every repetition succeeds.
            timed_out=any(r.timed_out for r in results),
            crashed=any(r.crashed for r in results),
            raw_stdout=(
                f"aggregated {len(results)} runs: {len(successful)} successful, "
                f"{sum(r.crashed for r in results)} crashed, "
                f"{sum(r.timed_out for r in results)} timed out; "
                "makespan/time/iterations averaged over successful runs only"
            ),
        )

    @staticmethod
    def _parse_solver_output(stdout: str, inst_file: Path) -> tuple[int, float, int, bool] | None:
        parts = stdout.split()
        if len(parts) < 4:
            return None
        reported = Path(parts[0]).stem.lower()
        if reported != inst_file.stem.lower():
            return None
        try:
            makespan = int(parts[1])
            besttime = float(parts[2])
            iterations = int(parts[3])
            if (makespan < 0 or not math.isfinite(makespan)
                    or besttime < 0 or not math.isfinite(besttime) or iterations < 0):
                return None
        except (ValueError, OverflowError):
            return None
        # Legacy solver output has four columns and no feasibility flag.
        feasible = True
        if len(parts) >= 5:
            token = parts[4].strip().lower()
            if token not in {"1", "true", "yes", "0", "false", "no"}:
                return None
            feasible = token in {"1", "true", "yes"}
        return makespan, besttime, iterations, feasible

    # ------------------------------------------------------------------ #
    def _aggregate(
        self,
        instance_results: list[InstanceResult],
        spec: EvalSpec,
        start_time: float,
        compile_log: str,
    ) -> EvaluationResult:
        if not instance_results:
            return EvaluationResult(
                fitness=1e6,
                instance_results=[],
                n_instances=0,
                n_successful=0,
                n_crashed=0,
                n_timed_out=0,
                total_iterations=0,
                mean_gap_pct=None,
                cache_hit=False,
                compile_ok=True,
                compile_log=compile_log[:4000],
                eval_seconds=time.time() - start_time,
                config_signature=spec.signature,
            )

        n_total = len(instance_results)
        n_succ = sum(1 for r in instance_results if not r.crashed and not r.timed_out)
        n_crashed = sum(1 for r in instance_results if r.crashed)
        n_timed_out = sum(1 for r in instance_results if r.timed_out)
        total_iters = sum((r.iterations or 0) for r in instance_results)
        fitness = sum(r.fitness for r in instance_results) / n_total

        gaps = [r.gap_pct for r in instance_results if r.gap_pct is not None]
        mean_gap = sum(gaps) / len(gaps) if gaps else None

        return EvaluationResult(
            fitness=fitness,
            instance_results=instance_results,
            n_instances=n_total,
            n_successful=n_succ,
            n_crashed=n_crashed,
            n_timed_out=n_timed_out,
            total_iterations=total_iters,
            mean_gap_pct=mean_gap,
            cache_hit=False,
            compile_ok=True,
            compile_log=compile_log[:4000],
            eval_seconds=time.time() - start_time,
            config_signature=spec.signature,
        )

    # ------------------------------------------------------------------ #
    def _cache_key(self, code_text: str, spec: EvalSpec) -> str:
        # Cache key includes:
        #  - patched-region code hash
        #  - compiler identifier (so different g++/optflags don't collide)
        #  - eval spec signature (label, instances, time_limit, seed, run count)
        #  - platform (so cached binaries from a different OS aren't reused)
        signature_text = "|".join(
            [
                "evaluator-validation-v2",
                sha256_text(code_text),
                self.builder.compiler_id,
                self.config.problem,
                self._source_hash,
                str(self.config.source_file),
                spec.signature,
                platform.system(),
                platform.machine(),
            ]
        )
        return sha256_text(signature_text)[:24]

    def _persist_cache(
        self,
        cache_path: Path,
        code_text: str,
        spec: EvalSpec,
        result: EvaluationResult,
    ) -> None:
        payload = {
            "code_hash": sha256_text(code_text),
            "compiler_id": self.builder.compiler_id,
            "platform": f"{platform.system()}|{platform.machine()}",
            "spec": {
                "label": spec.label,
                "time_limit": spec.time_limit,
                "seed": spec.seed,
                "instance_seed_vectors": [list(seeds) for seeds in spec.instance_seed_vectors],
                "runs_per_instance": spec.runs_per_instance,
                "instances": list(spec.instances),
                "signature": spec.signature,
            },
            "result": result.to_dict(),
        }
        write_json(cache_path, payload)

    def _load_cached(self, payload: dict) -> EvaluationResult:
        result_data = payload.get("result", {})
        instance_results = [
            InstanceResult(
                instance=ir["instance"],
                lower_bound=ir.get("lower_bound"),
                makespan=ir.get("makespan"),
                best_time=ir.get("best_time"),
                iterations=ir.get("iterations"),
                fitness=ir.get("fitness", 1e5),
                timed_out=ir.get("timed_out", False),
                crashed=ir.get("crashed", False),
            )
            for ir in result_data.get("instance_results", [])
        ]
        result = EvaluationResult(
            fitness=result_data.get("fitness", 1e6),
            instance_results=instance_results,
            n_instances=result_data.get("n_instances", len(instance_results)),
            n_successful=result_data.get("n_successful", 0),
            n_crashed=result_data.get("n_crashed", 0),
            n_timed_out=result_data.get("n_timed_out", 0),
            total_iterations=result_data.get("total_iterations", 0),
            mean_gap_pct=result_data.get("mean_gap_pct"),
            cache_hit=True,
            compile_ok=result_data.get("compile_ok", True),
            compile_log=result_data.get("compile_log", ""),
            eval_seconds=result_data.get("eval_seconds", 0.0),
            config_signature=result_data.get("config_signature", ""),
        )
        return result
