"""Baseline seed evaluation with per-evaluation random seed vectors.

Each seed (N5..N8) is patched into the configured problem solver, compiled,
then evaluated under the same protocol the search loop uses. Results are
written under ``results/<problem>/seeds``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .candidate import Candidate, EvaluationResult
from .config import FrameworkConfig
from .evaluator import Evaluator
from .seeds import discover_all_seeds, load_seeds
from .utils import ensure_dir, now_iso, write_json


# ---------------------------------------------------------------------------- #
def evaluate_seeds(
    config: FrameworkConfig,
    seed_names: Iterable[str] | None = None,
    modes: Iterable[str] = ("quick_evaluation", "evaluation"),
    force: bool = False,
) -> dict[str, dict[str, EvaluationResult]]:
    """Evaluate the given seeds (or all in ``seeds/``) and persist results."""
    if seed_names is None:
        seed_names = config.seed_neighbors or discover_all_seeds(config.seeds_dir)
    seeds = load_seeds(seed_names, config.seeds_dir)
    evaluator = Evaluator(config)
    out: dict[str, dict[str, EvaluationResult]] = {}

    seeds_dir = ensure_dir(config.seeds_results_dir)

    for seed in seeds:
        out[seed.name] = {}
        for mode in modes:
            normalized_mode = evaluator._normalize_mode(mode)
            spec = (
                evaluator.quick_evaluation_spec
                if normalized_mode == "quick_evaluation"
                else evaluator.evaluation_spec
            )
            persistent_path = seeds_dir / f"{seed.name}_{normalized_mode}.json"

            print(f"[seed {seed.name}/{normalized_mode}] evaluating ({len(spec.instances)} instances, "
                  f"time_limit={spec.time_limit}s)...")
            result = evaluator.evaluate_candidate(seed, mode=normalized_mode, force=force)
            print(f"[seed {seed.name}/{normalized_mode}] fitness={result.fitness:.4f} "
                  f"compile_ok={result.compile_ok} success={result.n_successful}/{result.n_instances}")
            _persist_seed_record(persistent_path, seed, normalized_mode, result, spec, evaluator)
            out[seed.name][normalized_mode] = result

    _write_summary(seeds_dir / "summary.json", out)
    _write_summary_md(seeds_dir / "summary.md", out)
    return out


# ---------------------------------------------------------------------------- #
def _maybe_reuse(path: Path, code_text: str, evaluator: Evaluator, mode: str) -> EvaluationResult | None:
    """Dynamic per-evaluation seed vectors make persistent result reuse invalid."""
    return None


def _hash_code(code_text: str) -> str:
    from .utils import sha256_text
    return sha256_text(code_text)


def _persist_seed_record(
    path: Path,
    seed: Candidate,
    mode: str,
    result: EvaluationResult,
    spec,
    evaluator: Evaluator,
) -> None:
    payload = {
        "seed_name": seed.name,
        "mode": mode,
        "code_hash": _hash_code(seed.code_text),
        "compiler_id": evaluator.builder.compiler_id,
        "ts": now_iso(),
        "spec": {
            "label": spec.label,
            "time_limit": spec.time_limit,
            "seed": spec.seed,
            "runs_per_instance": spec.runs_per_instance,
            "instances": list(spec.instances),
            "signature": result.config_signature,
        },
        "result": result.to_dict(),
    }
    write_json(path, payload)


def _result_from_payload(result_data: dict) -> EvaluationResult:
    from .candidate import InstanceResult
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
    return EvaluationResult(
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


# ---------------------------------------------------------------------------- #
def _write_summary(path: Path, results: dict) -> None:
    flattened = {
        seed_name: {
            mode: {
                "fitness": ev.fitness,
                "mean_gap_pct": ev.mean_gap_pct,
                "compile_ok": ev.compile_ok,
                "n_successful": ev.n_successful,
                "n_crashed": ev.n_crashed,
                "n_timed_out": ev.n_timed_out,
                "n_instances": ev.n_instances,
                "total_iterations": ev.total_iterations,
            }
            for mode, ev in modes.items()
        }
        for seed_name, modes in results.items()
    }
    write_json(path, {"ts": now_iso(), "results": flattened})


def _write_summary_md(path: Path, results: dict) -> None:
    lines = ["# Seed Baseline Summary", "", f"_generated {now_iso()}_", ""]
    lines.append("| Seed | Mode | Fitness | Mean Gap % | Success | Compile |")
    lines.append("|---|---|---|---|---|---|")
    for seed_name in sorted(results):
        for mode in sorted(results[seed_name]):
            ev = results[seed_name][mode]
            lines.append(
                f"| {seed_name} | {mode} | {ev.fitness:.4f} | "
                f"{ev.mean_gap_pct if ev.mean_gap_pct is not None else 'n/a'} | "
                f"{ev.n_successful}/{ev.n_instances} | {ev.compile_ok} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
