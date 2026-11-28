"""Final testing pipeline.

Runs the evolved Nx candidate together with all configured seed algorithms on
benchmark instances. Each algorithm gets two output files:

- ``<algorithm>.jsonl``: one JSON object per run.
- ``<algorithm>.csv``: per-instance aggregate over runs (avg and best).

After Nx has been tested, comparison tables are written by dataset and by
``dataset + instance size``.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from .bks import load_bounds, load_metadata, lookup_lower_bound, lookup_size
from .builder import Builder, run_solver
from .candidate import Candidate, InstanceResult
from .config import FrameworkConfig
from .seeds import discover_all_seeds, load_seeds
from .utils import (
    ensure_dir,
    iter_dataset_instances,
    load_evaluation_instance_files,
    patch_source,
    slugify,
)


# ---------------------------------------------------------------------------- #
@dataclass
class RunDetail:
    run_index: int
    seed: int
    result: InstanceResult


@dataclass
class InstanceAggregate:
    dataset: str
    instance: str
    path: str
    size: str
    lower_bound: int | None
    runs: list[RunDetail] = field(default_factory=list)

    @property
    def successful(self) -> list[RunDetail]:
        return [r for r in self.runs if not r.result.crashed and not r.result.timed_out and r.result.makespan is not None]

    @property
    def best_run(self) -> RunDetail | None:
        ok = self.successful
        if not ok:
            return None
        return min(
            ok,
            key=lambda r: (
                r.result.makespan if r.result.makespan is not None else 1 << 30,
                r.result.best_time if r.result.best_time is not None else float("inf"),
            ),
        )

    @staticmethod
    def _avg(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    def to_row(self) -> dict[str, object]:
        ok = self.successful
        best = self.best_run
        makespans = [float(r.result.makespan) for r in ok if r.result.makespan is not None]
        gaps = [float(r.result.gap_pct) for r in ok if r.result.gap_pct is not None]
        best_times = [float(r.result.best_time) for r in ok if r.result.best_time is not None]
        iterations = [float(r.result.iterations) for r in ok if r.result.iterations is not None]
        return {
            "dataset": self.dataset,
            "instance": self.instance,
            "size": self.size,
            "path": self.path,
            "lower_bound": self.lower_bound,
            "runs": len(self.runs),
            "n_successful": len(ok),
            "n_timed_out": sum(1 for r in self.runs if r.result.timed_out),
            "n_crashed": sum(1 for r in self.runs if r.result.crashed),
            "best_seed": best.seed if best else None,
            "best_makespan": best.result.makespan if best else None,
            "avg_makespan": self._avg(makespans),
            "best_gap_pct": best.result.gap_pct if best else None,
            "avg_gap_pct": self._avg(gaps),
            "best_time": best.result.best_time if best else None,
            "avg_best_time": self._avg(best_times),
            "best_iterations": best.result.iterations if best else None,
            "avg_iterations": self._avg(iterations),
        }

    def to_json(self) -> dict[str, object]:
        return {
            **self.to_row(),
            "run_details": [
                {
                    "run_index": detail.run_index,
                    "seed": detail.seed,
                    "makespan": detail.result.makespan,
                    "gap_pct": detail.result.gap_pct,
                    "best_time": detail.result.best_time,
                    "iterations": detail.result.iterations,
                    "timed_out": detail.result.timed_out,
                    "crashed": detail.result.crashed,
                    "raw_stdout": detail.result.raw_stdout,
                }
                for detail in self.runs
            ],
        }


@dataclass
class AlgorithmFinalResult:
    name: str
    candidate: Candidate
    time_limit: int
    seed: int
    runs_per_instance: int
    aggregates: list[InstanceAggregate] = field(default_factory=list)


@dataclass
class FinalTestSuiteResult:
    instances: list[tuple[str, Path]]
    algorithms: list[AlgorithmFinalResult]


# ---------------------------------------------------------------------------- #
def discover_test_instances(
    config: FrameworkConfig, allowed_groups: Iterable[str] | None = None
) -> list[tuple[str, Path]]:
    root = config.testing_dir
    if config.problem == "NPFSP" and root.resolve() == (config.problem_dir / "benchmark").resolve():
        # The benchmark tree also contains original multi-instance Taillard
        # files under raw/. Only normalized instances in the manifest are inputs.
        instances = discover_evaluation_instances(config)
    else:
        instances = [
            (_normalize_dataset_group(group), path)
            for group, path in iter_dataset_instances(root, config.final_test.instance_glob)
        ]
    if allowed_groups:
        wanted = {g.lower() for g in allowed_groups if g}
        if wanted:
            instances = [(g, p) for g, p in instances if g.lower() in wanted]
    return instances


def discover_evaluation_instances(config: FrameworkConfig) -> list[tuple[str, Path]]:
    """Return the configured evaluation_instances.csv list as final-test items."""
    paths = load_evaluation_instance_files(config.problem_dir, config.evaluation_file)
    return [(_dataset_for_path(config, path), path) for path in paths]


def run_algorithm_on_instances(
    config: FrameworkConfig,
    candidate: Candidate,
    algorithm_name: str,
    instances: list[tuple[str, Path]],
    out_dir: Path,
) -> AlgorithmFinalResult:
    """Run one algorithm on an explicit instance list and write summary outputs."""
    ensure_dir(out_dir)
    return _run_algorithm(
        config,
        candidate,
        algorithm_name,
        instances,
        out_dir,
        report_dataset_progress=False,
    )


def _normalize_dataset_group(group: str) -> str:
    parts = Path(group).parts
    if parts and parts[0].lower() == "hudata":
        return str(Path(*parts[1:])) if len(parts) > 1 else ""
    return group


def _dataset_for_path(config: FrameworkConfig, path: Path) -> str:
    try:
        group = str(path.parent.relative_to(config.testing_dir))
    except ValueError:
        try:
            group = str(path.parent.relative_to(config.problem_dir / "benchmark"))
        except ValueError:
            group = path.parent.name
    return _normalize_dataset_group("" if group == "." else group)

def load_candidate_from(path: str | Path | None, config: FrameworkConfig) -> Candidate:
    """Load the Nx candidate to test.

    Selection rules:
      1. ``path`` is a direct .cpp file -> load it.
      2. ``path`` is None -> use ``results/<problem>/evolution/<experiment>/final/best.cpp``.
    Seed algorithms are loaded separately and always run by ``run_final_tests``.
    """
    if path is None:
        best_path = config.evolution_dir / "final" / "best.cpp"
        if not best_path.exists():
            raise FileNotFoundError(
                f"No candidate path supplied and no evolution best at {best_path}. "
                f"Pass --candidate <file.cpp> or run the evolutionary search first."
            )
        return Candidate(
            code_text=best_path.read_text(encoding="utf-8"),
            name=f"Nx_{config.experiment_name}",
            origin="evolution",
        )

    p = Path(path)
    if not (p.suffix == ".cpp" and p.exists()):
        raise FileNotFoundError(f"Candidate .cpp not found: {path}")
    return Candidate(
        code_text=p.read_text(encoding="utf-8"),
        name=p.stem,
        origin="file",
    )


# ---------------------------------------------------------------------------- #
def run_final_tests(
    config: FrameworkConfig,
    nx_candidate: Candidate,
    run_name: str,
) -> FinalTestSuiteResult:
    instances = discover_test_instances(config, config.final_test.groups or None)
    if not instances:
        raise RuntimeError(
            f"No instances found under {config.testing_dir}. "
            f"Check the {config.problem}/benchmark directory."
        )

    wanted = {_algorithm_display_name(name) for name in config.final_test.algorithms}
    candidates: list[tuple[str, Candidate]] = []
    if not wanted or "Nx" in wanted:
        candidates.append(("Nx", nx_candidate))
    seed_names = config.seed_neighbors or discover_all_seeds(config.seeds_dir)
    for seed in load_seeds(seed_names, config.seeds_dir):
        seed_name = _algorithm_display_name(seed.name)
        if not wanted or seed_name in wanted:
            candidates.append((seed_name, seed))
    if "ORTools" in wanted:
        candidates.append(
            (
                "ORTools",
                Candidate(code_text="", name="ORTools", origin="external:ortools-cp-sat"),
            )
        )

    final_root = ensure_dir(config.final_test_dir)
    nx_out_dir = ensure_dir(final_root / run_name)
    print(
        f"[final] {len(instances)} instances, time_limit={config.final_test.time_limit}s, "
        f"runs={config.final_test.runs_per_instance}, seeds={_run_seeds(config)}, "
        f"workers={config.final_test.run_workers}"
    )
    suite = FinalTestSuiteResult(instances=instances, algorithms=[])

    for algorithm_name, candidate in candidates:
        out_dir = _algorithm_final_test_dir(final_root, run_name, algorithm_name)
        ensure_dir(out_dir)
        result = _run_algorithm(config, candidate, algorithm_name, instances, out_dir)
        suite.algorithms.append(result)

    if any(result.name == "Nx" for result in suite.algorithms):
        _write_comparisons(nx_out_dir, suite)
    else:
        print("[final] comparison tables skipped because Nx was not run")
    return suite


def _algorithm_final_test_dir(final_root: Path, run_name: str, algorithm_name: str) -> Path:
    if _algorithm_display_name(algorithm_name) == "Nx":
        return final_root / run_name
    return final_root


def run_final_test(
    config: FrameworkConfig,
    candidate: Candidate,
    run_name: str,
) -> AlgorithmFinalResult:
    """Backward-compatible single-candidate wrapper."""
    instances = discover_test_instances(config, config.final_test.groups or None)
    algorithm_name = _algorithm_display_name(slugify(candidate.name))
    final_root = ensure_dir(config.final_test_dir)
    out_dir = ensure_dir(_algorithm_final_test_dir(final_root, run_name, algorithm_name))
    result = _run_algorithm(config, candidate, algorithm_name, instances, out_dir)
    return result


# ---------------------------------------------------------------------------- #
def _run_algorithm(
    config: FrameworkConfig,
    candidate: Candidate,
    algorithm_name: str,
    instances: list[tuple[str, Path]],
    out_dir: Path,
    *,
    report_dataset_progress: bool = True,
) -> AlgorithmFinalResult:
    if _algorithm_display_name(algorithm_name) == "ORTools":
        return _run_ortools_algorithm(
            config,
            candidate,
            algorithm_name,
            instances,
            out_dir,
            report_dataset_progress=report_dataset_progress,
        )

    builder = Builder(config.compiler, ensure_dir(config.build_cache_dir))
    patched = patch_source(candidate.code_text, source_file=config.source_file)
    compile_result = builder.compile_text(patched)
    if not compile_result.ok or compile_result.binary_path is None:
        raise RuntimeError(
            f"Final candidate {algorithm_name} failed to compile:\n{compile_result.stderr}"
        )

    bounds_lower, _ = load_bounds(config.bounds_file)
    bounds_metadata = load_metadata(config.bounds_file)
    result = AlgorithmFinalResult(
        name=algorithm_name,
        candidate=candidate,
        time_limit=config.final_test.time_limit,
        seed=config.final_test.seed,
        runs_per_instance=config.final_test.runs_per_instance,
    )

    safe_name = slugify(result.name)
    suffix = f"{result.time_limit}s"
    code_path = out_dir / f"{safe_name}.cpp"
    jsonl_path = out_dir / f"{safe_name}-{suffix}-runs.jsonl"
    code_path.write_text(result.candidate.code_text, encoding="utf-8")
    jsonl_path.write_text("", encoding="utf-8")

    run_seeds = _run_seeds(config)
    workers = max(1, int(config.final_test.run_workers))
    dataset_aggs: dict[str, list[InstanceAggregate]] = {}
    dataset_done: dict[str, int] = {}
    dataset_total: dict[str, int] = {}
    if report_dataset_progress:
        for dataset, _ in instances:
            dataset_aggs.setdefault(dataset, [])
            dataset_done.setdefault(dataset, 0)
            dataset_total[dataset] = dataset_total.get(dataset, 0) + len(run_seeds)
    futures = {}

    print(f"[final:{algorithm_name}] candidate={candidate.name}")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for dataset, inst_path in instances:
            lb = lookup_lower_bound(inst_path, bounds_lower)
            aggregate = InstanceAggregate(
                dataset=dataset,
                instance=inst_path.stem,
                path=str(inst_path),
                size=_instance_size(inst_path, bounds_metadata),
                lower_bound=lb,
            )
            result.aggregates.append(aggregate)
            if report_dataset_progress:
                dataset_aggs[dataset].append(aggregate)
            for run_idx, run_seed in enumerate(run_seeds):
                future = pool.submit(
                    _run_one,
                    builder=builder,
                    binary_path=compile_result.binary_path,
                    inst_path=inst_path,
                    lower_bound=lb,
                    time_limit=config.final_test.time_limit,
                    seed=run_seed,
                    buffer_seconds=config.final_test.extra_subprocess_buffer,
                    cwd=config.base_dir,
                )
                futures[future] = (dataset, aggregate, run_idx, run_seed)

        for future in as_completed(futures):
            dataset, aggregate, run_idx, run_seed = futures[future]
            aggregate.runs.append(
                RunDetail(run_index=run_idx, seed=run_seed, result=future.result())
            )
            if report_dataset_progress:
                dataset_done[dataset] += 1
                if dataset_done[dataset] == dataset_total[dataset]:
                    for dataset_aggregate in dataset_aggs[dataset]:
                        dataset_aggregate.runs.sort(key=lambda r: r.run_index)
                    _print_dataset_summary(algorithm_name, dataset, dataset_aggs[dataset])

    for aggregate in result.aggregates:
        aggregate.runs.sort(key=lambda r: r.run_index)
    _write_algorithm_outputs(out_dir, result, config)
    return result


def _run_ortools_algorithm(
    config: FrameworkConfig,
    candidate: Candidate,
    algorithm_name: str,
    instances: list[tuple[str, Path]],
    out_dir: Path,
    *,
    report_dataset_progress: bool = True,
) -> AlgorithmFinalResult:
    bounds_lower, _ = load_bounds(config.bounds_file)
    bounds_metadata = load_metadata(config.bounds_file)
    result = AlgorithmFinalResult(
        name=algorithm_name,
        candidate=candidate,
        time_limit=config.final_test.time_limit,
        seed=config.final_test.seed,
        runs_per_instance=config.final_test.runs_per_instance,
    )

    safe_name = slugify(result.name)
    suffix = f"{result.time_limit}s"
    jsonl_path = out_dir / f"{safe_name}-{suffix}-runs.jsonl"
    jsonl_path.write_text("", encoding="utf-8")

    run_seeds = _run_seeds(config)
    workers = max(1, int(config.final_test.run_workers))
    dataset_aggs: dict[str, list[InstanceAggregate]] = {}
    dataset_done: dict[str, int] = {}
    dataset_total: dict[str, int] = {}
    if report_dataset_progress:
        for dataset, _ in instances:
            dataset_aggs.setdefault(dataset, [])
            dataset_done.setdefault(dataset, 0)
            dataset_total[dataset] = dataset_total.get(dataset, 0) + len(run_seeds)
    futures = {}

    print(
        f"[final:{algorithm_name}] OR-Tools CP-SAT via {sys.executable}; "
        f"cp_sat_workers={config.final_test.cp_sat_workers}"
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for dataset, inst_path in instances:
            lb = lookup_lower_bound(inst_path, bounds_lower)
            aggregate = InstanceAggregate(
                dataset=dataset,
                instance=inst_path.stem,
                path=str(inst_path),
                size=_instance_size(inst_path, bounds_metadata),
                lower_bound=lb,
            )
            result.aggregates.append(aggregate)
            if report_dataset_progress:
                dataset_aggs[dataset].append(aggregate)
            for run_idx, run_seed in enumerate(run_seeds):
                future = pool.submit(
                    _run_ortools_one,
                    problem=config.problem,
                    inst_path=inst_path,
                    lower_bound=lb,
                    time_limit=config.final_test.time_limit,
                    seed=run_seed,
                    cp_sat_workers=config.final_test.cp_sat_workers,
                    buffer_seconds=config.final_test.extra_subprocess_buffer,
                    cwd=config.base_dir,
                )
                futures[future] = (dataset, aggregate, run_idx, run_seed)

        for future in as_completed(futures):
            dataset, aggregate, run_idx, run_seed = futures[future]
            aggregate.runs.append(
                RunDetail(run_index=run_idx, seed=run_seed, result=future.result())
            )
            if report_dataset_progress:
                dataset_done[dataset] += 1
            if report_dataset_progress and dataset_done[dataset] == dataset_total[dataset]:
                for dataset_aggregate in dataset_aggs[dataset]:
                    dataset_aggregate.runs.sort(key=lambda r: r.run_index)
                _print_dataset_summary(algorithm_name, dataset, dataset_aggs[dataset])

    for aggregate in result.aggregates:
        aggregate.runs.sort(key=lambda r: r.run_index)
    _write_algorithm_outputs(out_dir, result, config)
    return result

def _print_dataset_summary(
    algorithm_name: str,
    dataset: str,
    aggregates: list[InstanceAggregate],
) -> None:
    rows = [agg.to_row() for agg in aggregates]
    best_gaps = [r["best_gap_pct"] for r in rows]
    avg_gaps = [r["avg_gap_pct"] for r in rows]
    mean_best_gap = _mean(best_gaps)
    mean_avg_gap = _mean(avg_gaps)
    successes = sum(int(r["n_successful"]) for r in rows)
    total_runs = sum(int(r["runs"]) for r in rows)
    print(
        f"[final:{algorithm_name}] dataset={dataset} done: "
        f"instances={len(rows)}, runs={successes}/{total_runs}, "
        f"mean_best_gap={_fmt_pct(mean_best_gap)}, mean_avg_gap={_fmt_pct(mean_avg_gap)}"
    )

def _run_one(
    builder: Builder,
    binary_path: Path,
    inst_path: Path,
    lower_bound: int | None,
    time_limit: int,
    seed: int,
    buffer_seconds: int,
    cwd: Path | None = None,
) -> InstanceResult:
    cmd = [
        str(binary_path),
        str(inst_path),
        str(lower_bound if lower_bound is not None else 0),
        str(time_limit),
        str(seed),
    ]
    proc, timeout = run_solver(
        cmd,
        time_limit=time_limit,
        env=builder.env_for_run(),
        cwd=cwd or builder.build_dir,
    )

    if proc.returncode != 0:
        return InstanceResult(
            instance=inst_path.stem,
            lower_bound=lower_bound,
            makespan=None,
            best_time=None,
            iterations=None,
            fitness=0.0,
            crashed=timeout is None,
            timed_out=timeout is not None,
            raw_stdout=timeout or ((proc.stdout or "") + (proc.stderr or "")),
        )

    parsed = _parse_solver_output(proc.stdout, inst_path)
    if parsed is None:
        return InstanceResult(
            instance=inst_path.stem,
            lower_bound=lower_bound,
            makespan=None,
            best_time=None,
            iterations=None,
            fitness=0.0,
            crashed=True,
            raw_stdout=proc.stdout,
        )
    makespan, besttime, iterations, feasible = parsed
    if not feasible:
        return InstanceResult(
            instance=inst_path.stem,
            lower_bound=lower_bound,
            makespan=None,
            best_time=None,
            iterations=None,
            fitness=0.0,
            crashed=True,
            raw_stdout=proc.stdout.strip(),
        )
    return InstanceResult(
        instance=inst_path.stem,
        lower_bound=lower_bound,
        makespan=int(makespan),
        best_time=float(besttime),
        iterations=int(iterations),
        fitness=0.0,
        raw_stdout=proc.stdout.strip(),
    )


def _run_ortools_one(
    problem: str,
    inst_path: Path,
    lower_bound: int | None,
    time_limit: int,
    seed: int,
    cp_sat_workers: int,
    buffer_seconds: int,
    cwd: Path | None = None,
) -> InstanceResult:
    cmd = [
        sys.executable,
        "-m",
        "autond.ortools_baseline",
        "--problem",
        problem,
        "--instance",
        str(inst_path),
        "--lower-bound",
        str(lower_bound if lower_bound is not None else 0),
        "--time-limit",
        str(time_limit),
        "--seed",
        str(seed),
        "--workers",
        str(max(1, int(cp_sat_workers))),
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd or inst_path.parent),
            capture_output=True,
            text=True,
            timeout=time_limit + buffer_seconds,
            errors="replace",
        )
    except subprocess.TimeoutExpired as exc:
        raw_stdout = (exc.stdout or "")[-1000:] if isinstance(exc.stdout, str) else ""
        parsed = _parse_solver_output(raw_stdout, inst_path)
        if parsed is not None:
            makespan, besttime, iterations, feasible = parsed
            if not feasible:
                return InstanceResult(
                    instance=inst_path.stem,
                    lower_bound=lower_bound,
                    makespan=None,
                    best_time=None,
                    iterations=None,
                    fitness=0.0,
                    crashed=True,
                    raw_stdout=raw_stdout.strip(),
                )
            return InstanceResult(
                instance=inst_path.stem,
                lower_bound=lower_bound,
                makespan=int(makespan),
                best_time=float(besttime),
                iterations=int(iterations),
                fitness=0.0,
                raw_stdout=raw_stdout.strip(),
            )
        return InstanceResult(
            instance=inst_path.stem,
            lower_bound=lower_bound,
            makespan=None,
            best_time=None,
            iterations=None,
            fitness=0.0,
            timed_out=True,
            raw_stdout=raw_stdout,
        )

    raw_output = ((proc.stdout or "") + (proc.stderr or "")).strip()
    parsed = _parse_solver_output(proc.stdout, inst_path)
    if parsed is None:
        return InstanceResult(
            instance=inst_path.stem,
            lower_bound=lower_bound,
            makespan=None,
            best_time=None,
            iterations=None,
            fitness=0.0,
            crashed=proc.returncode != 0,
            raw_stdout=raw_output,
        )
    makespan, besttime, iterations, feasible = parsed
    if not feasible:
        return InstanceResult(
            instance=inst_path.stem,
            lower_bound=lower_bound,
            makespan=None,
            best_time=None,
            iterations=None,
            fitness=0.0,
            crashed=True,
            raw_stdout=proc.stdout.strip(),
        )
    return InstanceResult(
        instance=inst_path.stem,
        lower_bound=lower_bound,
        makespan=int(makespan),
        best_time=float(besttime),
        iterations=int(iterations),
        fitness=0.0,
        raw_stdout=raw_output,
    )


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
    except ValueError:
        return None
    feasible = True
    if len(parts) >= 5:
        feasible = parts[4].strip().lower() not in {"0", "false", "no"}
    return makespan, besttime, iterations, feasible


# ---------------------------------------------------------------------------- #
def _write_algorithm_outputs(
    out_dir: Path,
    result: AlgorithmFinalResult,
    config: FrameworkConfig,
) -> None:
    safe_name = slugify(result.name)
    suffix = f"{result.time_limit}s"
    csv_path = out_dir / f"{safe_name}-{suffix}-summary.csv"
    jsonl_path = out_dir / f"{safe_name}-{suffix}-runs.jsonl"
    code_path = out_dir / f"{safe_name}.cpp"

    if result.candidate.code_text:
        code_path.write_text(result.candidate.code_text, encoding="utf-8")

    rows = [agg.to_row() for agg in result.aggregates]
    fieldnames = [
        "dataset", "instance", "size", "path", "lower_bound", "runs",
        "n_successful", "n_timed_out", "n_crashed", "best_seed",
        "best_makespan", "avg_makespan", "best_gap_pct", "avg_gap_pct",
        "best_time", "avg_best_time", "best_iterations", "avg_iterations",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row.get(k)) for k in fieldnames})

    with jsonl_path.open("w", encoding="utf-8") as fh:
        for detail in _algorithm_run_details(result):
            fh.write(json.dumps(detail, ensure_ascii=False) + "\n")
    print(f"[final:{result.name}] wrote {csv_path.name}, {jsonl_path.name}")


def _algorithm_run_details(result: AlgorithmFinalResult) -> list[dict[str, object]]:
    return _aggregate_run_details(result.name, result.aggregates)


def _aggregate_run_details(
    algorithm_name: str,
    aggregates: list[InstanceAggregate],
) -> list[dict[str, object]]:
    details: list[dict[str, object]] = []
    for aggregate in aggregates:
        for detail in aggregate.runs:
            details.append(
                {
                    "algorithm": algorithm_name,
                    "dataset": aggregate.dataset,
                    "instance": aggregate.instance,
                    "size": aggregate.size,
                    "path": aggregate.path,
                    "lower_bound": aggregate.lower_bound,
                    "run_index": detail.run_index,
                    "seed": detail.seed,
                    "makespan": detail.result.makespan,
                    "gap_pct": detail.result.gap_pct,
                    "best_time": detail.result.best_time,
                    "iterations": detail.result.iterations,
                    "timed_out": detail.result.timed_out,
                    "crashed": detail.result.crashed,
                    "raw_stdout": detail.result.raw_stdout,
                }
            )
    return details

def _write_comparisons(out_dir: Path, suite: FinalTestSuiteResult) -> None:
    by_algorithm = {result.name: result for result in suite.algorithms}
    algorithm_names = list(by_algorithm)
    _write_comparison_table(
        out_dir / "comparison_by_dataset.csv",
        suite.algorithms,
        group_key=lambda agg: (agg.dataset,),
        key_fields=["dataset"],
    )
    _write_comparison_table(
        out_dir / "comparison_by_dataset_size.csv",
        suite.algorithms,
        group_key=lambda agg: (agg.dataset, agg.size),
        key_fields=["dataset", "size"],
    )
    # Optional wide per-instance table for quick inspection.
    inst_rows: dict[tuple[str, str], dict[str, object]] = {}
    for result in suite.algorithms:
        for agg in result.aggregates:
            key = (agg.dataset, agg.instance)
            row = inst_rows.setdefault(key, {"dataset": agg.dataset, "instance": agg.instance, "size": agg.size})
            row[f"{result.name}_best"] = agg.to_row()["best_makespan"]
            row[f"{result.name}_avg"] = agg.to_row()["avg_makespan"]
    wide_path = out_dir / "comparison_by_instance.csv"
    fields = ["dataset", "instance", "size"] + [f"{name}_{metric}" for name in algorithm_names for metric in ("best", "avg")]
    with wide_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in sorted(inst_rows.values(), key=lambda r: (str(r["dataset"]), str(r["instance"]))):
            writer.writerow({k: _csv_value(row.get(k)) for k in fields})
    print(f"[final] comparison tables written to {out_dir}")


def _write_comparison_table(
    path: Path,
    results: list[AlgorithmFinalResult],
    group_key,
    key_fields: list[str],
) -> None:
    grouped: dict[tuple[str, ...], dict[str, dict[str, InstanceAggregate]]] = {}
    for result in results:
        for agg in result.aggregates:
            inst_key = f"{agg.dataset}/{agg.instance}"
            grouped.setdefault(tuple(group_key(agg)), {}).setdefault(result.name, {})[inst_key] = agg

    fields = key_fields + [
        "algorithm",
        "baseline",
        "n_instances",
        "best_makespan_delta",
        "best_makespan_delta_pct",
        "best_makespan_win",
        "best_makespan_tie",
        "best_makespan_loss",
        "best_makespan_wilcoxon_p",
        "avg_makespan_delta",
        "avg_makespan_delta_pct",
        "avg_makespan_win",
        "avg_makespan_tie",
        "avg_makespan_loss",
        "avg_makespan_wilcoxon_p",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for key in sorted(grouped):
            alg_map = grouped[key]
            nx_map = alg_map.get("Nx", {})
            if not nx_map:
                continue
            for baseline in sorted(name for name in alg_map if name != "Nx"):
                stats = _compare_nx_against_baseline(nx_map, alg_map[baseline])
                out = {field: key[i] for i, field in enumerate(key_fields)}
                out.update(
                    {
                        "algorithm": "Nx",
                        "baseline": baseline,
                        **stats,
                    }
                )
                writer.writerow({k: _csv_value(out.get(k)) for k in fields})


def _compare_nx_against_baseline(
    nx_map: dict[str, InstanceAggregate],
    baseline_map: dict[str, InstanceAggregate],
) -> dict[str, object]:
    stats: dict[str, object] = {"n_instances": 0}
    compared_instances: set[str] = set()
    for metric in ("best_makespan", "avg_makespan"):
        metric_stats, compared = _compare_metric_nx_view(nx_map, baseline_map, metric)
        stats.update(metric_stats)
        compared_instances.update(compared)
    stats["n_instances"] = len(compared_instances)
    return stats


def _compare_metric_nx_view(
    nx_map: dict[str, InstanceAggregate],
    baseline_map: dict[str, InstanceAggregate],
    metric: str,
) -> tuple[dict[str, object], set[str]]:
    deltas: list[float] = []
    delta_pcts: list[float] = []
    compared: set[str] = set()
    wins = ties = losses = 0

    for inst_key in sorted(set(nx_map) & set(baseline_map)):
        nx_value = nx_map[inst_key].to_row().get(metric)
        baseline_value = baseline_map[inst_key].to_row().get(metric)
        if nx_value is None or nx_value == "" or baseline_value is None or baseline_value == "":
            continue
        nx = float(nx_value)
        baseline = float(baseline_value)
        delta = nx - baseline
        deltas.append(delta)
        if baseline != 0:
            delta_pcts.append(delta / baseline * 100.0)
        if nx < baseline:
            wins += 1
        elif nx > baseline:
            losses += 1
        else:
            ties += 1
        compared.add(inst_key)

    return (
        {
            f"{metric}_delta": _mean(deltas),
            f"{metric}_delta_pct": _mean(delta_pcts),
            f"{metric}_win": wins,
            f"{metric}_tie": ties,
            f"{metric}_loss": losses,
            f"{metric}_wilcoxon_p": _wilcoxon_signed_rank_p_value(deltas),
        },
        compared,
    )


def _wilcoxon_signed_rank_p_value(deltas: list[float]) -> float | None:
    """Two-sided Wilcoxon signed-rank p-value for paired Nx-baseline deltas."""
    nonzero = [d for d in deltas if d != 0]
    if not nonzero:
        return None
    ranks = _signed_ranks(nonzero)
    positive = sum(rank for delta, rank in ranks if delta > 0)
    total = sum(rank for _, rank in ranks)
    statistic = min(positive, total - positive)
    if len(ranks) <= 25:
        return _wilcoxon_exact_p_value([rank for _, rank in ranks], statistic)
    mean = total / 2.0
    variance = sum(rank * rank for _, rank in ranks) / 4.0
    if variance <= 0:
        return None
    z = (statistic - mean + 0.5) / math.sqrt(variance)
    return min(1.0, 2.0 * _normal_cdf(z))


def _signed_ranks(deltas: list[float]) -> list[tuple[float, float]]:
    ordered = sorted((abs(delta), idx, delta) for idx, delta in enumerate(deltas))
    ranks_by_idx: dict[int, float] = {}
    rank = 1
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[j][0] == ordered[i][0]:
            j += 1
        avg_rank = (rank + rank + (j - i) - 1) / 2.0
        for _, idx, _ in ordered[i:j]:
            ranks_by_idx[idx] = avg_rank
        rank += j - i
        i = j
    return [(delta, ranks_by_idx[idx]) for idx, delta in enumerate(deltas)]


def _wilcoxon_exact_p_value(ranks: list[float], statistic: float) -> float:
    scaled_ranks = [int(round(rank * 2)) for rank in ranks]
    observed = int(round(statistic * 2))
    total = sum(scaled_ranks)
    counts: dict[int, int] = {0: 1}
    for rank in scaled_ranks:
        next_counts = counts.copy()
        for value, count in counts.items():
            next_counts[value + rank] = next_counts.get(value + rank, 0) + count
        counts = next_counts
    extreme = sum(count for value, count in counts.items() if min(value, total - value) <= observed)
    return min(1.0, extreme / (2 ** len(scaled_ranks)))


def _normal_cdf(value: float) -> float:
    return 0.5 * math.erfc(-value / math.sqrt(2.0))

# ---------------------------------------------------------------------------- #
def _algorithm_display_name(name: str) -> str:
    clean = name.removeprefix("seed_")
    if clean.lower() == "nx":
        return "Nx"
    if clean.lower() == "ortools":
        return "ORTools"
    return clean

def _run_seeds(config: FrameworkConfig) -> list[int]:
    return _run_seeds_from(config.final_test.seed, config.final_test.runs_per_instance)


def _run_seeds_from(seed: int, n_runs: int) -> list[int]:
    return [int(seed) + i for i in range(max(1, int(n_runs)))]


def _instance_size(path: Path, metadata: dict[str, dict[str, object]] | None = None) -> str:
    if metadata:
        size = lookup_size(path, metadata)
        if size:
            return size
    try:
        first = path.read_text(encoding="utf-8").splitlines()[0].strip().split()
        if len(first) >= 2:
            return f"{int(first[0])}x{int(first[1])}"
    except Exception:
        pass
    return "unknown"


def _mean(values: Iterable[object]) -> float | None:
    vals = [float(v) for v in values if v is not None and v != ""]
    return sum(vals) / len(vals) if vals else None


def _fmt_pct(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.2f}%"
    return "n/a"


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value) if value is not None else "n/a"

def _csv_value(value: object) -> object:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6f}"
    return value
