"""Typed configuration for the evolutionary framework.

Config is loaded from a YAML or JSON file (YAML if PyYAML is installed,
otherwise JSON only).  All keys have sensible defaults so a fresh user
can run with an empty config.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from .utils import BASE_DIR, BENCHMARK_DATA_DIR


# ---------------------------------------------------------------------------- #
#  Sub-configs
# ---------------------------------------------------------------------------- #


@dataclass
class CompilerConfig:
    cxx: str = "g++"                 # compiler executable (auto-detected at runtime)
    std: str = "c++17"
    optimization: str = "-O2"
    extra_flags: list[str] = field(default_factory=list)
    timeout_seconds: int = 60        # compile timeout

    @property
    def identifier(self) -> str:
        flags = " ".join([self.optimization, f"-std={self.std}", *self.extra_flags])
        return f"{self.cxx}|{flags}"


@dataclass
class EvaluationConfig:
    """Two-tier evaluation over configured benchmark instances."""

    quick_evaluation_time_limit: int = 20
    quick_evaluation_seed: int = 666

    evaluation_time_limit: int = 90
    evaluation_seed: int = 666

    instance_workers: int = 60
    quick_runs_per_instance: int = 1
    extra_subprocess_buffer: int = 5
    enable_disk_cache: bool = False


@dataclass
class FinalTestConfig:
    time_limit: int = 60
    seed: int = 0
    groups: list[str] = field(default_factory=list)
    instance_glob: str = "*.fjs"
    extra_subprocess_buffer: int = 10
    runs_per_instance: int = 5
    run_workers: int = 20
    cp_sat_workers: int = 1
    algorithms: list[str] = field(default_factory=list)


@dataclass
class LLMConfig:
    provider: str = "codex"
    model: str = "gpt-6-luna"
    max_tokens: int = 8192
    temperature: float = 0.7
    api_key_env: str = ""
    api_base_url: str = ""
    openai_organization: str = ""
    request_timeout: float = 90.0
    max_retries: int = 3
    retry_delay: float = 5.0
    log_prompts: bool = True
    fallback_to_mock: bool = True
    codex_command: str = "codex"
    # Empty means ~/.codex, deliberately ignoring inherited CODEX_HOME.
    codex_home: str = ""
    codex_timeout: float = 600.0
    codex_reasoning_effort: str = "medium"


@dataclass
class SearchConfig:
    population_size: int = 24
    elite_size: int = 6
    n_generations: int = 20
    n_offspring: int = 16
    use_reflection: bool = False
    use_crossover: bool = True
    repair_attempts: int = 1
    parent_tournament_size: int = 3
    operator_weights: dict[str, float] = field(default_factory=dict)
    # Empty/None means all available variation operators. A non-empty list
    # constrains only the current experiment's operator pool; implementations
    # remain available for future experiments.
    enabled_operators: list[str] | None = None
    operator_min_quota: int = 1
    operator_schedule_explore_bias: float = 0.35
    operator_schedule_exploit_bias: float = 0.35
    rng_seed: int = 12345
    early_stop_no_improve: int = 0
    resume: bool = False
    resume_from_generation: int = 0
    prompt_instance_results: bool = True
    analysis_interval: int = 4
    use_evolution_memory: bool = True
    offspring_max_workers: int = 8
    # Use gap-vector diversity for crossover parent selection. Diversity does
    # not affect survival selection.
    use_diversity: bool = True
    protect_instance_champions: bool = False
    # Refresh the previous generation's elites once before parent selection.
    # Applies to AutoND only; fresh scores replace old scores.
    use_elite_reevaluation: bool = True


@dataclass
class ReEvoConfig:
    """Optional upstream FE budget; None uses the project generation budget."""

    max_fe: int | None = None
    mutation_rate: float = 0.5
    external_knowledge: str = ""


@dataclass
class HerculesConfig:
    """Parameters of the standard Hercules baseline (not Hercules-p)."""

    max_fe: int = 500
    mutation_rate: float = 0.5
    core_size: int = 5
    abstraction_fraction: float = 0.7
    external_knowledge: str = ""


@dataclass
class FrameworkConfig:
    problem: str = "JSP"
    experiment_name: str = "default"
    base_dir: Path = field(default_factory=lambda: BASE_DIR)
    benchmark_dir: Path = field(default_factory=lambda: BENCHMARK_DATA_DIR)
    quick_evaluation_file: Path | None = None
    evaluation_file: Path | None = None
    testing_dir: Path = field(default_factory=lambda: BENCHMARK_DATA_DIR)
    results_dir: Path = field(default_factory=lambda: BASE_DIR / "results")
    evolution_output_dir: Path | None = None
    source_file: Path | None = None
    seeds_dir: Path | None = None
    bounds_file: Path | None = None
    seed_neighbors: list[str] = field(default_factory=lambda: ["N5", "N6", "N7", "N8"])
    compiler: CompilerConfig = field(default_factory=CompilerConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    final_test: FinalTestConfig = field(default_factory=FinalTestConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    hercules: HerculesConfig = field(default_factory=HerculesConfig)
    reevo: ReEvoConfig = field(default_factory=ReEvoConfig)

    @property
    def problem_dir(self) -> Path:
        return self.base_dir / self.problem

    @property
    def problem_results_dir(self) -> Path:
        return self.results_dir / self.problem.lower()

    @property
    def evolution_dir(self) -> Path:
        if self.evolution_output_dir is not None:
            return self.evolution_output_dir
        return self.problem_results_dir / "evolution" / self.experiment_name

    @property
    def seeds_results_dir(self) -> Path:
        return self.problem_results_dir / "seeds"

    @property
    def eval_cache_dir(self) -> Path:
        return self.problem_results_dir / "evaluations"

    @property
    def build_cache_dir(self) -> Path:
        return self.problem_results_dir / "builds"

    @property
    def final_test_dir(self) -> Path:
        return self.problem_results_dir / "final_test"

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        for key, value in list(out.items()):
            if isinstance(value, Path):
                out[key] = str(value)
        return out


# ---------------------------------------------------------------------------- #
#  Loading
# ---------------------------------------------------------------------------- #


def _coerce_paths(cfg: FrameworkConfig) -> None:
    cfg.base_dir = Path(cfg.base_dir)
    cfg.benchmark_dir = Path(cfg.benchmark_dir)
    cfg.quick_evaluation_file = Path(cfg.quick_evaluation_file) if cfg.quick_evaluation_file else None
    cfg.evaluation_file = Path(cfg.evaluation_file) if cfg.evaluation_file else None
    cfg.testing_dir = Path(cfg.testing_dir)
    cfg.results_dir = Path(cfg.results_dir)
    cfg.evolution_output_dir = Path(cfg.evolution_output_dir) if cfg.evolution_output_dir else None
    cfg.source_file = Path(cfg.source_file) if cfg.source_file else None
    cfg.seeds_dir = Path(cfg.seeds_dir) if cfg.seeds_dir else None
    cfg.bounds_file = Path(cfg.bounds_file) if cfg.bounds_file else None
    _apply_problem_defaults(cfg)


def _apply_problem_defaults(cfg: FrameworkConfig) -> None:
    problem = str(cfg.problem or "JSP").upper()
    if problem not in {"JSP", "FJSP", "NPFSP"}:
        raise ValueError(f"Unsupported problem: {cfg.problem!r}; expected JSP, FJSP or NPFSP")
    cfg.problem = problem

    problem_dir = cfg.base_dir / problem
    default_benchmark = cfg.base_dir / "benchmark"

    if cfg.benchmark_dir == default_benchmark:
        cfg.benchmark_dir = problem_dir / "benchmark"
    if cfg.testing_dir == default_benchmark:
        cfg.testing_dir = cfg.benchmark_dir
    manifest = problem_dir / ("development.csv" if problem in {"JSP", "FJSP"} else "evaluation_instances.csv")
    if cfg.quick_evaluation_file is None:
        cfg.quick_evaluation_file = manifest
    if cfg.evaluation_file is None:
        cfg.evaluation_file = manifest

    if cfg.source_file is None:
        cfg.source_file = problem_dir / f"{problem}.cpp"
    if cfg.seeds_dir is None:
        cfg.seeds_dir = problem_dir / "seeds"
    if cfg.bounds_file is None:
        cfg.bounds_file = problem_dir / "bks.json"

    if problem in {"JSP", "NPFSP"} and cfg.final_test.instance_glob == "*.fjs":
        cfg.final_test.instance_glob = "*.txt"


def _merge(target: Any, source: dict[str, Any]) -> None:
    """Recursively merge ``source`` into the dataclass ``target`` in-place."""
    for key, value in source.items():
        if not hasattr(target, key):
            raise ValueError(
                f"Unknown config key {key!r} for {type(target).__name__}. "
                "Check spelling and nesting."
            )
        current = getattr(target, key)
        if isinstance(value, dict) and hasattr(current, "__dataclass_fields__"):
            _merge(current, value)
        else:
            setattr(target, key, value)


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> FrameworkConfig:
    """Load a config from disk (YAML or JSON), then apply optional overrides."""
    cfg = FrameworkConfig()
    if path is not None:
        raw = _read_config_file(Path(path))
        _merge(cfg, raw)
    if overrides:
        _merge(cfg, overrides)
    _coerce_paths(cfg)
    return cfg


def _read_config_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()

    if suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot read YAML config {path}: PyYAML is not installed "
                f"(`pip install pyyaml`). Use a .json config instead, "
                f"or install PyYAML."
            ) from exc
        loaded = yaml.safe_load(text) or {}
    elif suffix == ".json":
        loaded = json.loads(text) if text.strip() else {}
    else:
        raise ValueError(f"Unsupported config format: {path.suffix}")

    if not isinstance(loaded, dict):
        raise ValueError(f"Config file {path} must define a top-level mapping")
    return loaded


# ---------------------------------------------------------------------------- #
#  Helpers
# ---------------------------------------------------------------------------- #


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default
