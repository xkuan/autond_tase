"""Run an evolutionary search experiment.

Usage:

    python scripts/run_evolution.py
    python scripts/run_evolution.py exp1
    python scripts/run_evolution.py exp1 --config configs/custom.json
    python scripts/run_evolution.py --mock-llm  # force offline mock
    python scripts/run_evolution.py --provider openai --model gpt-4o-mini
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autond.config import load_config
from autond.search import EvolutionarySearch


def main() -> int:
    parser = argparse.ArgumentParser(description="Run an LLM-driven evolutionary search")
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Deprecated alias for the experiment_name positional argument",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Explicit YAML/JSON config path; defaults to configs/<experiment_name>.json",
    )
    parser.add_argument("--generations", type=int, default=None, help="Override n_generations")
    parser.add_argument("--problem", choices=["JSP", "FJSP", "NPFSP", "jsp", "fjsp", "npfsp"], default=None, help="Problem profile to run")
    parser.add_argument("--mock-llm", action="store_true", help="Force the offline mock LLM backend")
    parser.add_argument(
        "--provider",
        choices=["codex", "anthropic", "openai", "mock"],
        default=None,
        help="Override llm.provider in config",
    )
    parser.add_argument("--model", type=str, default=None, help="Override llm.model in config")
    parser.add_argument(
        "--seed-neighbors",
        type=str,
        default=None,
        help="Override seed-neighbor list (comma-separated)",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default=None,
        help="Deprecated alias for --seed-neighbors",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from a previous generation snapshot")
    parser.add_argument("--resume-dir", type=Path, help="Resume in the original experiment directory using its saved configuration")
    parser.add_argument(
        "--resume-from",
        type=int,
        default=None,
        help="Generation number to resume from (default: latest gen_XXX snapshot)",
    )
    args = parser.parse_args()


    experiment_name = args.name or "default"
    repo_root = Path(__file__).resolve().parent.parent
    config_path = args.config or repo_root / "configs" / f"{experiment_name}.json"
    if not config_path.exists():
        parser.error(f"Config file not found: {config_path}")

    overrides: dict = {}
    overrides["experiment_name"] = experiment_name
    if args.problem is not None:
        overrides["problem"] = args.problem.upper()
    if args.generations is not None:
        overrides["search"] = {"n_generations": int(args.generations)}
    if args.resume:
        search_overrides = overrides.setdefault("search", {})
        search_overrides["resume"] = True
    if args.resume_from is not None:
        search_overrides = overrides.setdefault("search", {})
        search_overrides["resume"] = True
        search_overrides["resume_from_generation"] = int(args.resume_from)
    if args.mock_llm:
        llm_overrides = overrides.setdefault("llm", {})
        llm_overrides["provider"] = "mock"
    if args.provider:
        llm_overrides = overrides.setdefault("llm", {})
        llm_overrides["provider"] = args.provider
    if args.model:
        llm_overrides = overrides.setdefault("llm", {})
        llm_overrides["model"] = args.model
    seed_neighbors_arg = args.seed_neighbors if args.seed_neighbors is not None else args.seeds
    if seed_neighbors_arg:
        overrides["seed_neighbors"] = [
            s.strip() for s in seed_neighbors_arg.split(",") if s.strip()
        ]

    if args.resume_dir is not None:
        metadata_path = args.resume_dir / "experiment.json"
        if not metadata_path.exists():
            parser.error(f"Missing resume metadata: {metadata_path}")
        saved = json.loads(metadata_path.read_text(encoding="utf-8"))
        if saved.get("method", "autond") != "autond":
            parser.error("Resume directory belongs to a different method")
        if args.problem is not None and args.problem.upper() != saved["config"]["problem"]:
            parser.error("Resume problem does not match the saved experiment")
        config = load_config(overrides=saved["config"])
        overrides.pop("experiment_name", None)
        from autond.config import _merge, _coerce_paths
        _merge(config, overrides)
        config.search.resume = True
        config.evolution_output_dir = args.resume_dir.resolve()
        _coerce_paths(config)
    else:
        config = load_config(config_path, overrides=overrides)
        if config.search.resume:
            if not (config.evolution_dir / "experiment.json").exists():
                parser.error("No saved experiment found; use --resume-dir with its original directory")
        else:
            from autond.utils import slugify
            model_label = "mock" if config.llm.provider == "mock" else config.llm.model.removeprefix("gpt-")
            config.experiment_name = f"autond_{config.problem.lower()}_{slugify(model_label)}_{datetime.now():%Y%m%d-%H%M}"
            if config.evolution_output_dir is None:
                config.evolution_output_dir = config.base_dir / ".autond" / config.experiment_name
            if config.evolution_dir.exists():
                parser.error(f"Experiment directory already exists: {config.evolution_dir}; use --resume-dir")
    search = EvolutionarySearch(config)
    population = search.run()

    best = population.best()
    if best is not None:
        print(f"\nBest candidate: {best.name}  fitness={best.best_fitness:.4f}")
        print(f"  -> {config.evolution_dir}/final/best.cpp")
    else:
        print("No surviving candidates.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
