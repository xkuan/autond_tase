"""OR-Tools CP-SAT baseline runner for JSP and FJSP instances."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from ortools.sat.python import cp_model


@dataclass(frozen=True)
class OperationOption:
    machine: int
    duration: int


def _data_lines(path: Path) -> list[str]:
    lines: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        lines.append(stripped)
    return lines


def read_jsp(path: Path) -> list[list[OperationOption]]:
    lines = _data_lines(path)
    if not lines:
        raise ValueError(f"empty JSP instance: {path}")
    header = [int(float(token)) for token in lines[0].split()]
    if len(header) < 2:
        raise ValueError(f"invalid JSP header in {path}")
    n_jobs, n_machines = header[0], header[1]
    values = [int(float(token)) for line in lines[1:] for token in line.split()]
    expected = n_jobs * n_machines * 2
    if len(values) < expected:
        raise ValueError(f"JSP instance {path} has {len(values)} data values, expected {expected}")
    machine_values = values[0:expected:2]
    zero_based = 0 in machine_values
    jobs: list[list[OperationOption]] = []
    cursor = 0
    for _ in range(n_jobs):
        ops: list[OperationOption] = []
        for _ in range(n_machines):
            machine = values[cursor]
            duration = values[cursor + 1]
            cursor += 2
            if zero_based:
                machine += 1
            if not 1 <= machine <= n_machines:
                raise ValueError(f"machine id {machine} out of range in {path}")
            ops.append(OperationOption(machine=machine, duration=duration))
        jobs.append(ops)
    return jobs


def read_fjsp(path: Path) -> tuple[int, list[list[list[OperationOption]]]]:
    lines = _data_lines(path)
    if not lines:
        raise ValueError(f"empty FJSP instance: {path}")
    header = [int(float(token)) for token in lines[0].split()]
    if len(header) < 2:
        raise ValueError(f"invalid FJSP header in {path}")
    n_jobs, n_machines = header[0], header[1]
    values = [int(float(token)) for line in lines[1:] for token in line.split()]
    cursor = 0
    raw_jobs: list[list[list[OperationOption]]] = []
    machine_values: list[int] = []
    for _ in range(n_jobs):
        if cursor >= len(values):
            raise ValueError(f"missing FJSP job data in {path}")
        op_count = values[cursor]
        cursor += 1
        job: list[list[OperationOption]] = []
        for _ in range(op_count):
            if cursor >= len(values):
                raise ValueError(f"missing FJSP option count in {path}")
            option_count = values[cursor]
            cursor += 1
            options: list[OperationOption] = []
            for _ in range(option_count):
                if cursor + 1 >= len(values):
                    raise ValueError(f"truncated FJSP option data in {path}")
                machine = values[cursor]
                duration = values[cursor + 1]
                cursor += 2
                machine_values.append(machine)
                options.append(OperationOption(machine=machine, duration=duration))
            if not options:
                raise ValueError(f"FJSP operation without machine options in {path}")
            job.append(options)
        raw_jobs.append(job)

    zero_based = 0 in machine_values
    jobs: list[list[list[OperationOption]]] = []
    for job in raw_jobs:
        converted_job: list[list[OperationOption]] = []
        for options in job:
            converted_options = [
                OperationOption(machine=opt.machine + 1 if zero_based else opt.machine, duration=opt.duration)
                for opt in options
            ]
            for option in converted_options:
                if not 1 <= option.machine <= n_machines:
                    raise ValueError(f"machine id {option.machine} out of range in {path}")
            converted_job.append(converted_options)
        jobs.append(converted_job)
    return n_machines, jobs


class _BestTimeCallback(cp_model.CpSolverSolutionCallback):
    def __init__(self) -> None:
        super().__init__()
        self.best_objective: int | None = None
        self.best_time: float | None = None

    def on_solution_callback(self) -> None:
        objective = int(round(self.ObjectiveValue()))
        if self.best_objective is None or objective < self.best_objective:
            self.best_objective = objective
            self.best_time = float(self.WallTime())


def solve_jsp(
    instance_path: Path,
    time_limit: int,
    seed: int,
    cp_sat_workers: int,
) -> tuple[int | None, float | None, int, dict[str, object]]:
    fixed_jobs = read_jsp(instance_path)
    jobs = [[[op] for op in job] for job in fixed_jobs]
    n_machines = max(option.machine for job in fixed_jobs for option in job)
    return _solve_alternative_model(
        instance_path=instance_path,
        n_machines=n_machines,
        jobs=jobs,
        time_limit=time_limit,
        seed=seed,
        cp_sat_workers=cp_sat_workers,
    )


def solve_fjsp(
    instance_path: Path,
    time_limit: int,
    seed: int,
    cp_sat_workers: int,
) -> tuple[int | None, float | None, int, dict[str, object]]:
    n_machines, jobs = read_fjsp(instance_path)
    return _solve_alternative_model(
        instance_path=instance_path,
        n_machines=n_machines,
        jobs=jobs,
        time_limit=time_limit,
        seed=seed,
        cp_sat_workers=cp_sat_workers,
    )


def _solve_alternative_model(
    *,
    instance_path: Path,
    n_machines: int,
    jobs: list[list[list[OperationOption]]],
    time_limit: int,
    seed: int,
    cp_sat_workers: int,
) -> tuple[int | None, float | None, int, dict[str, object]]:
    model = cp_model.CpModel()
    horizon = max(1, sum(max(option.duration for option in options) for job in jobs for options in job))
    machine_intervals: dict[int, list[cp_model.IntervalVar]] = {m: [] for m in range(1, n_machines + 1)}
    operation_starts: list[list[cp_model.IntVar]] = []
    operation_ends: list[list[cp_model.IntVar]] = []

    for job_idx, job in enumerate(jobs):
        starts: list[cp_model.IntVar] = []
        ends: list[cp_model.IntVar] = []
        for op_idx, options in enumerate(job):
            start = model.NewIntVar(0, horizon, f"s_j{job_idx}_o{op_idx}")
            end = model.NewIntVar(0, horizon, f"e_j{job_idx}_o{op_idx}")
            presences: list[cp_model.BoolVar] = []
            for alt_idx, option in enumerate(options):
                presence = model.NewBoolVar(f"p_j{job_idx}_o{op_idx}_a{alt_idx}")
                alt_start = model.NewIntVar(0, horizon, f"as_j{job_idx}_o{op_idx}_a{alt_idx}")
                alt_end = model.NewIntVar(0, horizon, f"ae_j{job_idx}_o{op_idx}_a{alt_idx}")
                interval = model.NewOptionalIntervalVar(
                    alt_start,
                    option.duration,
                    alt_end,
                    presence,
                    f"i_j{job_idx}_o{op_idx}_a{alt_idx}_m{option.machine}",
                )
                model.Add(start == alt_start).OnlyEnforceIf(presence)
                model.Add(end == alt_end).OnlyEnforceIf(presence)
                presences.append(presence)
                machine_intervals[option.machine].append(interval)
            model.AddExactlyOne(presences)
            starts.append(start)
            ends.append(end)
        operation_starts.append(starts)
        operation_ends.append(ends)

    for job_idx, job in enumerate(jobs):
        for op_idx in range(len(job) - 1):
            model.Add(operation_starts[job_idx][op_idx + 1] >= operation_ends[job_idx][op_idx])

    for intervals in machine_intervals.values():
        if intervals:
            model.AddNoOverlap(intervals)

    makespan = model.NewIntVar(0, horizon, "makespan")
    last_ends = [operation_ends[job_idx][-1] for job_idx, job in enumerate(jobs) if job]
    model.AddMaxEquality(makespan, last_ends)
    model.Minimize(makespan)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.random_seed = int(seed)
    solver.parameters.num_search_workers = max(1, int(cp_sat_workers))
    callback = _BestTimeCallback()
    status = solver.Solve(model, callback)
    status_name = solver.StatusName(status)
    has_solution = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    best_makespan = int(round(solver.ObjectiveValue())) if has_solution else None
    best_time = callback.best_time if callback.best_time is not None else (solver.WallTime() if has_solution else None)
    details = {
        "solver": "OR-Tools CP-SAT",
        "instance": str(instance_path),
        "status": status_name,
        "objective": best_makespan,
        "best_objective_bound": solver.BestObjectiveBound() if has_solution else None,
        "wall_time": solver.WallTime(),
        "best_time": best_time,
        "branches": solver.NumBranches(),
        "conflicts": solver.NumConflicts(),
        "cp_sat_workers": max(1, int(cp_sat_workers)),
        "seed": int(seed),
    }
    return best_makespan, best_time, solver.NumBranches(), details


def main() -> int:
    parser = argparse.ArgumentParser(description="Run OR-Tools CP-SAT on one JSP/FJSP instance")
    parser.add_argument("--problem", choices=["JSP", "FJSP", "NPFSP", "jsp", "fjsp", "npfsp"], required=True)
    parser.add_argument("--instance", type=Path, required=True)
    parser.add_argument("--lower-bound", type=int, default=0)
    parser.add_argument("--time-limit", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    problem = args.problem.upper()
    if problem in {"JSP", "NPFSP"}:
        if problem == "NPFSP":
            jobs = read_jsp(args.instance)
            if any([op.machine for op in job] != list(range(1, len(job) + 1)) for job in jobs):
                parser.error("NPFSP requires the common route 0..M-1 in input files")
        makespan, best_time, branches, details = solve_jsp(
            args.instance,
            args.time_limit,
            args.seed,
            args.workers,
        )
    else:
        makespan, best_time, branches, details = solve_fjsp(
            args.instance,
            args.time_limit,
            args.seed,
            args.workers,
        )

    if makespan is None or best_time is None:
        print(json.dumps(details, ensure_ascii=False))
        return 2
    print(f"{args.instance} {makespan} {best_time:.3f} {branches}")
    print(json.dumps(details, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
