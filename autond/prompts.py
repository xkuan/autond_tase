"""Problem-aware prompt templates for evolutionary operators."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
import re
from textwrap import dedent


@dataclass(frozen=True)
class PromptSpec:
    name: str
    system: str
    task: str
    inout: str
    hard_constraints: str
    directions: str
    headers: str
    example: str
    goal_i1: str
    goal_m2_extra: str
    goal_m3_extra: str


def _clean(text: str) -> str:
    return dedent(text).strip()


FJSP_SPEC = PromptSpec(
    name="FJSP",
    system=_clean(
        """
        You are an expert C++ programmer and metaheuristic researcher
        specializing in tabu search for the Flexible Job Shop Scheduling Problem (FJSP).
        You are evolving the ``tabu_search`` function inside an existing C++ solver.
        The surrounding framework is fixed.

        Your goal: evolve this function so the solver explores stronger same-machine
        and cross-machine neighborhoods, uses smarter aspiration / tabu acceptance,
        avoids cycling, and keeps per-iteration cost low.
        """
    ),
    task=_clean(
        """
        Implement the function:
            void tabu_search(Solution& sol, const std::vector<Block>& blocks, SearchState& state);
        inside an existing FJSP tabu-search solver (file: FJSP.cpp).
        You may redesign same-machine and cross-machine neighborhood generation and
        move-selection logic freely, but nothing outside this function may change.
        """
    ),
    inout=_clean(
        """
        Parameters:
        - `sol`: the current Solution; improve or perturb it in place.
        - `blocks`: critical blocks on the current critical path.
        - `state`: search state with iteration, tabu tenure, and RNG.

        Apply exactly one same-machine move via `apply_move(sol, move, state)`,
        one cross-machine reassignment via `try_cross_machine_move`, or call
        `random_move(sol, state, k, allow_cross_machine)` as fallback.
        """
    ),
    hard_constraints=_clean(
        """
        - Do not add #include, namespaces, classes, structs, globals, or main().
        - Use the FJSP scaffold API below and only standard-library facilities whose headers are already included. For example, `std::vector` and `std::queue` are available, but `std::unordered_set` is not.
        - Never apply a move unless `is_feasible(sol, move)` is true.
        - Avoid tabu moves unless using aspiration based on estimated makespan.
        - The function must terminate; no infinite loops.
        - Keep runtime reasonable; avoid explosive enumeration.
        - Output exactly one fenced ```cpp ... ``` block with the complete function.
        - First line inside the block: a single `//` comment summarizing the strategy.
        - No prose outside the code block; no other comments in the code.
        """
    ),
    directions=_clean(
        """
        Promising design directions you may combine:
        - Prioritize blocks by length, machine load, alternative-machine flexibility, or criticality before enumeration.
        - Stage candidate filtering: cheap structural checks first, then `estimate_move` or cheap cross-machine estimates only for survivors.
        - Keep a small elite candidate set instead of storing every legal move.
        - Mix intensification and diversification: light randomisation among similarly good moves.
        - Use candidate budgets or early-accept logic when a clearly strong move is found.
        """
    ),
    headers=_clean(
        """
        The code works with the following C++ structs and helpers (already implemented; do NOT redefine them):

        struct Move { int machine; int u; int v; bool backward; };
        struct Block { int machine; int start_pos; int end_pos; int length() const; };
        struct MachineOption { int machine; int processing_time; };

        struct Instance {
            int N, M, total_operations;
            std::vector<int> job_predecessor, job_successor, op_job, op_index_in_job;
            std::vector<std::vector<MachineOption>> options;
            int processing_time_on(int op, int machine) const;
        };

        struct Solution {
            const Instance* instance;
            int makespan;
            std::vector<std::vector<int>> machine_sequence;
            std::vector<int> machine_op_count, op_machine, op_processing_time;
            std::vector<int> makespan_tail_ops, op_q_value, op_start_time, op_pos_on_mach;
            int getEndTime(int op) const;
            int getMachPred(int op) const;
            int getMachSucc(int op) const;
            int getJobPred(int op) const;
            int getJobSucc(int op) const;
        };

        struct SearchState { int iteration; int tabu_tenure; int random_int(int n); };

        Indexing and move conventions:
        - Operation IDs and machine IDs start at 1. On machine `m`, valid occupied positions are `1` through `sol.machine_op_count[m]`. Block endpoints are inclusive.
        - `getMachPred`, `getMachSucc`, `getJobPred`, and `getJobSucc` return `0` when the neighbor does not exist, including when passed `0`. Stop chain traversal at `0`. For a bounded same-machine scan, use the occupied positions directly.
        - `Move{m, u, v, false}` inserts `u` after `v`, and `Move{m, u, v, true}` inserts `v` before `u`. In both cases `u` must precede `v` on `m` in the current schedule.
        - `processing_time_on(op, m)` returns `-1` when `m` is ineligible. For cross-machine moves, use an entry in `sol.instance->options[op]` on a different machine and choose an insertion position from `1` through `sol.machine_op_count[m] + 1`.
        - `state.random_int(n)` returns a value from `1` through `n` for positive `n`.

        Helper functions:
        - std::vector<Block> calculate_blocks(const Solution& sol);
        - void calculate_q_value(Solution& sol);
        - bool is_feasible(const Solution& sol, const Move& move);
        - bool is_tabu(const Solution& sol, const Move& move, SearchState& state);
        - int estimate_move(const Solution& sol, const Move& mv);
        - bool apply_move(Solution& sol, const Move& move, SearchState& state);
        - bool try_cross_machine_move(Solution& sol, SearchState* state, int op, int new_machine, int insert_pos, int new_time);
        - void random_move(Solution& sol, SearchState& state, int steps, bool allow_cross_machine);
        Calling `is_tabu` registers the resulting solution hash when it is not already tabu, so avoid calling it repeatedly for the same candidate.
        """
    ),
    example=_clean(
        """
        void tabu_search(Solution& sol, const std::vector<Block>& blocks, SearchState& state) {
            Move temp_move;
            std::vector<Move> candidates;
            int best_neighbor_makespan = std::numeric_limits<int>::max();
            auto update_candidate = [&](int est, const Move& mv) {
                if (est < best_neighbor_makespan) {
                    best_neighbor_makespan = est;
                    candidates.clear();
                    candidates.push_back(mv);
                } else if (est == best_neighbor_makespan) {
                    candidates.push_back(mv);
                }
            };
            for (const auto& block : blocks) {
                if (block.length() <= 1) continue;
                int machine = block.machine;
                int first_op = sol.machine_sequence[machine][block.start_pos];
                int second_op = sol.machine_sequence[machine][block.start_pos + 1];
                temp_move = {machine, first_op, second_op, true};
                if (is_feasible(sol, temp_move) && !is_tabu(sol, temp_move, state)) {
                    update_candidate(estimate_move(sol, temp_move), temp_move);
                }
            }
            if (candidates.empty()) random_move(sol, state, 2, true);
            else apply_move(sol, candidates[state.random_int(candidates.size()) - 1], state);
        }
        """
    ),
    goal_i1="Write a fresh FJSP tabu-search neighborhood heuristic from scratch.",
    goal_m2_extra="The pruning rule must depend on FJSP structure such as block position, machine load, alternative-machine flexibility, processing time, or ranks from the parent metrics.",
    goal_m3_extra="The extension should preferably involve cross-machine reassignment or a new same-machine move pattern.",
)

JSP_SPEC = PromptSpec(
    name="JSP",
    system=_clean(
        """
        You are an expert C++ programmer and metaheuristic researcher
        specializing in tabu search for the Job Shop Scheduling Problem (JSP).
        You are evolving the ``tabu_search`` function inside an existing C++ solver.
        The surrounding framework is fixed.

        Your goal: evolve this function so the solver explores stronger JSP critical-block
        neighborhoods, uses smarter aspiration / tabu acceptance, avoids cycling, and keeps
        per-iteration cost low. JSP operations have fixed machines; do not introduce FJSP-style
        cross-machine reassignment or alternative-machine logic.
        """
    ),
    task=_clean(
        """
        Implement the function:
            void tabu_search(Solution& sol, const std::vector<Block>& blocks, SearchState& state);
        inside an existing JSP tabu-search solver (file: JSP.cpp).
        You may redesign JSP same-machine critical-block neighborhood generation and
        move-selection logic freely, but nothing outside this function may change.
        """
    ),
    inout=_clean(
        """
        Parameters:
        - `sol`: the current Solution; improve or perturb it in place.
        - `blocks`: critical blocks on the current critical path.
        - `state`: search state containing tabu/hash data.

        Apply exactly one move via `apply_move(sol, move, state)`, or call
        `random_move(sol, state, k)` as fallback.
        `random_int(n)` returns a 1-based random integer in [1, n].
        """
    ),
    hard_constraints=_clean(
        """
        - Do not add #include, namespaces, classes, structs, globals, or main().
        - Use ONLY symbols declared in JSP.cpp (see Library Context below).
        - Never apply a move unless `is_feasible(sol, move)` is true.
        - Avoid tabu moves unless using aspiration based on estimated makespan.
        - JSP has fixed operation-machine assignments: do not use cross-machine
          reassignment, alternative-machine selection, or FJSP-only helpers such as
          `try_cross_machine_move`.
        - The function must terminate; no infinite loops.
        - Keep runtime reasonable; avoid explosive enumeration.
        - Output exactly one fenced ```cpp ... ``` block with the complete function.
        - First line inside the block: a single `//` comment summarizing the strategy.
        - No prose outside the code block; no other comments in the code.
        """
    ),
    directions=_clean(
        """
        Promising design directions you may combine:
        - Combine or selectively prune JSP N5/N6/N7/N8-style neighborhoods:
          block-head moves inside the block, block-tail moves inside the block,
          moving the block head after operations beyond the block, and moving the
          block tail before operations before the block.
        - Prioritize blocks by length, machine load, current operation timing, q-value,
          estimated slack, or whether head/tail operations have job predecessors/successors.
        - Stage candidate filtering: cheap structural checks first, then `Estimate_Move`
          only for survivors. `calculate_q_value(sol)` has already been called by `solve`
          before this function.
        - Keep a small elite candidate set instead of storing every legal move.
        - Mix intensification and diversification: light randomisation among similarly good moves.
        - Use candidate budgets, pass ordering, early-accept logic, or aspiration when
          a tabu move has an estimated makespan better than the current `sol.makespan`.
        - Vary fallback strength (`random_move(sol, state, k)`) based on whether no
          feasible move exists, all moves are tabu, or only weak moves survive filtering.
        """
    ),
    headers=_clean(
        """
        The code works with the following C++ structs and helpers (already implemented; do NOT redefine them):

        struct Move { int machine; int u; int v; bool backward; };
        struct Block { int machine; int start_pos; int end_pos; int length() const; };

        struct Instance {
            int N, M, total_operations;
            std::vector<int> op_machine_id;
            std::vector<int> op_proc_time;
            std::vector<int> job_predecessor;
            std::vector<int> job_successor;
        };

        struct IntMatrix {
            int* operator[](int row);
            const int* operator[](int row) const;
        };

        struct Solution {
            const Instance* instance;
            int makespan;
            IntMatrix machine_sequence;
            std::vector<int> makespan_tail_ops;
            std::vector<int> op_q_value;
            std::vector<int> op_start_time;
            std::vector<int> op_pos_on_mach;
            int getEndTime(int op) const;
            int getMachPred(int op) const;
            int getMachSucc(int op) const;
            int getJobPred(int op) const;
            int getJobSucc(int op) const;
        };

        struct SearchState;

        `SearchState` is opaque inside `tabu_search`: do not read, write, or invent
        any of its members. Only pass the supplied `state` object to helper functions.

        `machine_sequence[machine]` is a raw `int*` row, not a `std::vector<int>`.
        Index it directly with positions 1..`sol.instance->N`; do not bind a row to
        a vector reference, copy it into a vector, or call `.size()` on it.

        Helper functions (use as black boxes):
        - std::vector<Block> calculate_blocks(const Solution& sol);
        - void calculate_q_value(Solution& sol);
        - bool is_feasible(const Solution& sol, const Move& move);
        - bool is_tabu(const Solution& sol, const Move& move, SearchState& state);
        - int Estimate_Move(const Solution& sol, const Move& mv);
        - void apply_move(Solution& sol, const Move& move, SearchState& state);
        - void random_move(Solution& sol, SearchState& state, int JumpLen);
        - int random_int(int n);

        JSP move semantics:
        - `Move{machine, u, v, false}` means put operation `u` after operation `v`
          on the same machine.
        - `Move{machine, u, v, true}` means put operation `v` before operation `u`
          on the same machine.
        - Machine and position arrays are 1-based. For JSP each machine has exactly
          `sol.instance->N` operations, so valid positions are 1..N.
        """
    ),
    example=_clean(
        """
        void tabu_search(Solution& sol, const std::vector<Block>& blocks, SearchState& state) {
            // Length-prioritized JSP N6/N8 shortlist with tabu aspiration.
            Move best_move{0, 0, 0, false};
            bool have_best = false;
            int best_est = std::numeric_limits<int>::max();
            auto consider = [&](const Move& mv) {
                if (!is_feasible(sol, mv)) return;
                int est = Estimate_Move(sol, mv);
                bool tabu = is_tabu(sol, mv, state);
                if (!tabu || est < sol.makespan) {
                    if (!have_best || est < best_est || (est == best_est && random_int(2) == 1)) {
                        best_move = mv;
                        best_est = est;
                        have_best = true;
                    }
                }
            };
            for (int pass = 0; pass < 2; ++pass) {
                for (const auto& block : blocks) {
                    if (block.length() <= 1) continue;
                    int machine = block.machine;
                    int head = sol.machine_sequence[machine][block.start_pos];
                    int tail = sol.machine_sequence[machine][block.end_pos];
                    if (pass == 0 && sol.getJobPred(head) != 0) {
                        for (int pos = block.start_pos + 1; pos <= block.end_pos; ++pos) {
                            int v = sol.machine_sequence[machine][pos];
                            consider({machine, head, v, true});
                        }
                    } else if (pass == 1 && sol.getJobSucc(tail) != 0) {
                        for (int pos = block.start_pos; pos < block.end_pos; ++pos) {
                            int u = sol.machine_sequence[machine][pos];
                            consider({machine, u, tail, false});
                        }
                    }
                }
            }
            if (have_best) apply_move(sol, best_move, state);
            else random_move(sol, state, 2);
        }
        """
    ),
    goal_i1="Write a fresh JSP tabu-search neighborhood heuristic from scratch.",
    goal_m2_extra="The pruning rule should depend on JSP structure such as block position, machine load, operation timing, q-value, head/tail job predecessor/successor status, or ranks from the parent metrics.",
    goal_m3_extra="The extension should add a new executable JSP same-machine branch or candidate source such as an N7/N8 outside-block probe, staged filter, aspiration rule, or diversification trigger.",
)


NPFSP_SPEC = PromptSpec(**{
    field.name: re.sub(r"\bJSP\b", "NPFSP", getattr(JSP_SPEC, field.name))
    for field in fields(PromptSpec)
})
NPFSP_SPEC = replace(
    NPFSP_SPEC,
    system=NPFSP_SPEC.system.replace(
        "Job Shop Scheduling Problem", "Non-Permutation Flow Shop Scheduling Problem"
    ) + "\nAll jobs visit machines 1..M in that order. Each machine may use a different job order. "
        "Minimize makespan; there are unlimited intermediate buffers and no blocking, "
        "no-wait, setup-time, or machine-assignment decisions.",
    task=NPFSP_SPEC.task + "\nThis is non-permutation flow shop scheduling: change an operation's "
        "position on ONE machine. Do not enforce a common permutation across machines.",
    example=NPFSP_SPEC.example.replace("pass == 0 && sol.getJobPred(head) != 0", "pass == 0")
        .replace("pass == 1 && sol.getJobSucc(tail) != 0", "pass == 1"),
    directions=NPFSP_SPEC.directions + "\n- Exploit the common route: machine indices identify "
        "upstream/downstream stages. Consider bottleneck loads, stage position and idle time. "
        "Job identity is (op - 1) / sol.instance->M; operation IDs are 1-based.\n"
        "- Every structurally valid same-machine insertion is feasible in this unlimited-buffer "
        "flow shop. The is_feasible helper checks the insertion structure.\n"
        "- Estimate_Move is a ranking estimate, not a guaranteed exact makespan; "
        "apply_move recomputes affected timings.",
)


def get_prompt_spec(problem: str = "FJSP") -> PromptSpec:
    return {"JSP": JSP_SPEC, "FJSP": FJSP_SPEC, "NPFSP": NPFSP_SPEC}[
        str(problem or "FJSP").upper()
    ]


def system_prompt(problem: str = "FJSP") -> str:
    return get_prompt_spec(problem).system


SYSTEM_PROMPT = system_prompt("FJSP")

PROMPT_REQUIRED_VARIATION = _clean(
    """
    For this variation operator, make a concrete structural change that is visible in code.
    The change must affect at least one of:
    - move patterns or block traversal;
    - operation selection, filtering, or insertion/probe positions;
    - candidate budget, scoring, or tie-breaking;
    - tabu/aspiration acceptance;
    - fallback diversification when no strong candidate exists.

    Do not merely rename variables, reorder equivalent checks, or restate the parent's
    existing staged-filter/elite-shortlist pattern. The first-line `//` summary must name
    the main structural change you introduced.
    """
)


def _section(title: str, body: str) -> str:
    body = (body or "").strip()
    if not body:
        return ""
    return f"# {title}\n{body}"


def _compose(*blocks: str) -> str:
    return "\n\n".join(b.strip() for b in blocks if b and b.strip())


def _format_metrics(metrics: dict | None) -> str:
    if not metrics:
        return "(no eval results yet)"
    parts = []
    if metrics.get("eval_scope"):
        parts.append(f"eval_scope={metrics['eval_scope']}")
    for key in ("fitness", "mean_gap_pct", "n_successful", "n_crashed", "n_timed_out"):
        if key in metrics and metrics[key] is not None:
            parts.append(f"{key}={metrics[key]}")
    summary = ", ".join(parts) or "(empty)"

    instance_results = metrics.get("instance_results")
    if not instance_results:
        return summary

    has_ranks = any(r.get("rank") is not None for r in instance_results)
    has_meta = any(r.get("n_jobs") is not None for r in instance_results)
    header_parts = ["instance"]
    if has_meta:
        header_parts.extend(["size", "LB"])
    header_parts.extend(["makespan", "gap%", "best_time", "best_iter"])
    if has_ranks:
        header_parts.append("rank")
    lines = [summary, "", f"Per-instance results ({' | '.join(header_parts)}):"]

    for r in instance_results:
        gap = f"{r['gap_pct']}%" if r.get("gap_pct") is not None else "n/a"
        bt = r.get("best_time", "n/a")
        it = r.get("iterations", "n/a")
        parts = [f"{r['instance']:>12s}"]
        if has_meta:
            nj, nm = r.get("n_jobs"), r.get("n_machines")
            size_str = f"{nj}x{nm}" if nj is not None and nm is not None else "n/a"
            lb = r.get("lower_bound")
            parts.append(f"{size_str:>7s}")
            parts.append(f"{str(lb) if lb is not None else 'n/a':>6s}")
        parts.extend([f"{r['makespan']:>8}", f"{gap:>7s}", f"{bt:>9}", f"{it:>5}"])
        if has_ranks:
            rank = r.get("rank")
            parts.append(f"#{rank}" + (" *best*" if rank == 1 else "") if rank is not None else "n/a")
        lines.append("  " + " | ".join(parts))
    return "\n".join(lines)


def _format_parent_block(label: str, code: str, metrics: dict | None = None) -> str:
    metrics_line = f"metrics: {_format_metrics(metrics)}\n" if metrics is not None else ""
    return f"### Parent: {label}\n{metrics_line}```cpp\n{code.strip()}\n```\n"


def _format_indexed_parents(parents: list[tuple[str, str, dict | None]]) -> str:
    return "\n".join(_format_parent_block(label, code, metrics) for label, code, metrics in parents)


def _problem_context(spec: PromptSpec, *, include_example: bool = False) -> list[str]:
    sections = [
        _section("Function Interface", spec.inout),
        _section("Hard Constraints", spec.hard_constraints),
        _section("Design Directions", spec.directions),
        _section("Library Context", spec.headers),
    ]
    if include_example and spec.example:
        sections.append(_section("Example Implementation (API/style reference only; do not copy verbatim)", spec.example))
    return sections


def _build_prompt(operator_goal: str, *, parents_block: str = "", include_example: bool = False, problem: str = "FJSP") -> str:
    spec = get_prompt_spec(problem)
    blocks = [spec.task, _section("Operator Goal", operator_goal)]
    if parents_block:
        blocks.append(_section("Parent Heuristics", parents_block))
        blocks.append(_section("Required Structural Change", PROMPT_REQUIRED_VARIATION))
        blocks.append(
            _section(
                "Evaluation Scope",
                "Parent metrics in this prompt are quick_evaluation metrics. "
                "They are the only fitness values used for ordinary parent selection, survival, "
                "reflection comparisons, and operator credit. Evaluation results are intentionally "
                "not mixed into these metrics.",
            )
        )
    blocks.extend(_problem_context(spec, include_example=include_example))
    return _compose(*blocks)


_GOAL_E1 = """
Create a structurally DIFFERENT child heuristic inspired by the parents.
- Reuse useful ideas, but do not copy either parent.
- Change at least one major aspect: block prioritization, neighborhood size/shape, candidate budgeting, filtering order, aspiration rule, or tie handling.
- The child should feel like a new heuristic family, not a minor edit.
"""

_GOAL_E2 = """
SYNTHESIZE the parents into a new child heuristic.
- Infer the useful shared backbone of the parents (do not print the analysis).
- Keep the strongest common ideas, then add ONE concrete new twist.
- The twist must be implemented as executable control-flow or candidate-generation logic, not just a different numeric threshold.
"""

_GOAL_E1_ELITE = """
Perform a BIASED crossover between two parent heuristics.
- Parent No.1 is the elite parent and should contribute most of the final structure.
- Parent No.2 should contribute only selective useful ideas, for example one filtering rule, one tie-break, or one diversification step.
- Explicitly alter one mechanism from the elite parent so the child is not only an elite copy.
"""

_GOAL_M1 = """
Create a LARGER-NEIGHBORHOOD mutation of the parent heuristic.
- Preserve the parent's overall spirit, but consider more move options per block.
- Include at least one move pattern or probe that the parent did not already enumerate.
- Keep the added cost controlled: prefer cheap structural pre-checks before expensive estimates.
"""

_GOAL_M2 = """
Create a PRUNING-FOCUSED mutation of the parent heuristic.
- Add stronger early filtering, candidate budgets, or cheap structural checks BEFORE expensive evaluation.
- {extra}
- Improve efficiency without collapsing the search into a trivial greedy rule.
"""

_GOAL_M3 = """
Create an EXTENSION mutation of the parent heuristic.
- Keep the parent's core behaviour recognisable.
- Add ONE OR TWO extra mechanisms such as a new candidate source, an early-accept rule, an aspiration-by-makespan rule, or a diversification trigger.
- {extra}
"""

_GOAL_M4 = """
Create an ABLATION mutation of the parent heuristic.
- Remove or simplify one or two non-essential mechanisms from the parent.
- State the ablated mechanism in the first-line summary and compensate with a simpler but still meaningful candidate-selection rule.
- Keep the result valid and competitive; do NOT collapse to a trivial baseline.
"""

_GOAL_M5 = """
Create a CONTROL-FLOW mutation of the parent heuristic.
- Reorganise loop order, block traversal order, candidate evaluation order, or early-stop behaviour.
- The new control flow must change which candidates are visited first or when enumeration stops.
"""

_GOAL_M6 = """
Create a REFACTORING mutation of the parent heuristic.
- Keep the same overall search idea, but make the code structure cleaner or slightly more efficient.
- Avoid purely cosmetic edits; the refactoring should improve clarity OR execution behaviour.
- Still make one small behavioral change such as a different tie-break, budget cap, fallback trigger, or candidate prefilter.
"""

_GOAL_EOH_M1 = """
Create a new algorithm that has a DIFFERENT FORM but remains a modified
version of the parent algorithm.
- Preserve the useful intent of the parent while changing how that intent is
  implemented.
- The result must be recognisably derived from the parent, not an unrelated
  algorithm created from scratch.
"""

_GOAL_EOH_M2 = """
Identify the parent's main algorithm parameters and create a new algorithm
with DIFFERENT PARAMETER SETTINGS.
- Parameters may include candidate budgets, filtering thresholds, shortlist
  sizes, aspiration margins, stopping limits, or scoring/tie-break weights.
- Keep the parent algorithm's overall structure and change the settings in a
  coherent way rather than applying arbitrary numeric edits.
"""

_GOAL_MM1 = """
Create a MEMORY-GUIDED STABLE-IMPROVEMENT mutation of the parent heuristic.
- Treat the supplied evaluation memory as advisory evidence, not a mandatory recipe.
- Select exactly ONE broadly effective finding that is clearly applicable to the parent's code.
- Integrate it with the smallest coherent structural change; do not stack multiple memory ideas.
- Preserve the parent's useful backbone and produce a genuinely executable variation, not a copy of a remembered candidate.
"""

_GOAL_MM2 = """
Create a MEMORY-GUIDED RISK-REMOVAL mutation of the parent heuristic.
- Focus on the memory's ineffective or harmful findings.
- Identify at most ONE matching high-risk mechanism in the parent, then remove, replace, or guard it.
- Preserve unrelated strengths and compensate with a simple, evidence-consistent selection rule when needed.
- Do not apply broad memory recommendations that are unrelated to the detected risk.
"""

_GOAL_MM3 = """
Create a MEMORY-GUIDED REGIME-SPECIALIST mutation of the parent heuristic.
- Use the parent's code and per-instance metrics to select at most ONE relevant instance- or regime-specific finding from memory.
- Add a targeted mechanism, trigger, or bounded alternative that addresses that regime.
- Guard the specialized behaviour so it does not dominate unrelated instances.
- If no specialized finding clearly matches, make a conservative structural variation instead of forcing memory advice.
"""


def init_prompt(problem: str = "FJSP") -> str:
    spec = get_prompt_spec(problem)
    goal = spec.goal_i1 + "\n- Pick a clear strategy for block ordering, candidate generation, filtering, tie breaking, and final move choice."
    return _build_prompt(goal, include_example=True, problem=problem)


def crossover_difference_prompt(parent_a_code: str, parent_b_code: str, parent_a_metrics: dict | None, parent_b_metrics: dict | None, problem: str = "FJSP") -> str:
    parents_block = _format_indexed_parents([("No.1", parent_a_code, parent_a_metrics), ("No.2", parent_b_code, parent_b_metrics)])
    return _build_prompt(_GOAL_E1, parents_block=parents_block, problem=problem)


def crossover_synthesis_prompt(parent_a_code: str, parent_b_code: str, parent_a_metrics: dict | None, parent_b_metrics: dict | None, problem: str = "FJSP") -> str:
    parents_block = _format_indexed_parents([("No.1", parent_a_code, parent_a_metrics), ("No.2", parent_b_code, parent_b_metrics)])
    return _build_prompt(_GOAL_E2, parents_block=parents_block, problem=problem)


def crossover_elite_prompt(elite_code: str, helper_code: str, elite_metrics: dict | None, helper_metrics: dict | None, problem: str = "FJSP") -> str:
    parents_block = _format_indexed_parents([("No.1 (elite)", elite_code, elite_metrics), ("No.2 (helper)", helper_code, helper_metrics)])
    return _build_prompt(_GOAL_E1_ELITE, parents_block=parents_block, problem=problem)


def _mutation_prompt(goal: str, parent_code: str, parent_metrics: dict | None, problem: str) -> str:
    parents_block = _format_parent_block("Parent", parent_code, parent_metrics)
    return _build_prompt(goal, parents_block=parents_block, problem=problem)


def mutation_neighborhood_prompt(parent_code: str, parent_metrics: dict | None, problem: str = "FJSP") -> str:
    return _mutation_prompt(_GOAL_M1, parent_code, parent_metrics, problem)


def mutation_prune_prompt(parent_code: str, parent_metrics: dict | None, problem: str = "FJSP") -> str:
    spec = get_prompt_spec(problem)
    return _mutation_prompt(_GOAL_M2.format(extra=spec.goal_m2_extra), parent_code, parent_metrics, problem)


def mutation_extend_prompt(parent_code: str, parent_metrics: dict | None, problem: str = "FJSP") -> str:
    spec = get_prompt_spec(problem)
    return _mutation_prompt(_GOAL_M3.format(extra=spec.goal_m3_extra), parent_code, parent_metrics, problem)


def mutation_ablate_prompt(parent_code: str, parent_metrics: dict | None, problem: str = "FJSP") -> str:
    return _mutation_prompt(_GOAL_M4, parent_code, parent_metrics, problem)


def mutation_controlflow_prompt(parent_code: str, parent_metrics: dict | None, problem: str = "FJSP") -> str:
    return _mutation_prompt(_GOAL_M5, parent_code, parent_metrics, problem)


def mutation_refactor_prompt(parent_code: str, parent_metrics: dict | None, problem: str = "FJSP") -> str:
    return _mutation_prompt(_GOAL_M6, parent_code, parent_metrics, problem)


def mutation_eoh_m1_prompt(parent_code: str, parent_metrics: dict | None, problem: str = "FJSP") -> str:
    """EoH m1: different form, but still a modified parent algorithm."""
    return _mutation_prompt(_GOAL_EOH_M1, parent_code, parent_metrics, problem)


def mutation_eoh_m2_prompt(parent_code: str, parent_metrics: dict | None, problem: str = "FJSP") -> str:
    """EoH m2: identify and alter the parent's main parameter settings."""
    return _mutation_prompt(_GOAL_EOH_M2, parent_code, parent_metrics, problem)


def mutation_memory_stable_prompt(parent_code: str, parent_metrics: dict | None, problem: str = "FJSP") -> str:
    """mm1: integrate one broadly supported memory finding."""
    return _mutation_prompt(_GOAL_MM1, parent_code, parent_metrics, problem)


def mutation_memory_risk_prompt(parent_code: str, parent_metrics: dict | None, problem: str = "FJSP") -> str:
    """mm2: remove or guard one memory-identified harmful mechanism."""
    return _mutation_prompt(_GOAL_MM2, parent_code, parent_metrics, problem)


def mutation_memory_specialist_prompt(parent_code: str, parent_metrics: dict | None, problem: str = "FJSP") -> str:
    """mm3: apply one relevant regime-specific memory finding."""
    return _mutation_prompt(_GOAL_MM3, parent_code, parent_metrics, problem)


def reflection_prompt(candidate_code: str, candidate_metrics: dict | None, elite_code: str, elite_metrics: dict | None, problem: str = "FJSP") -> str:
    operator_goal = """
We just produced a new candidate but it is not as good as the current elite. Analyse the difference INTERNALLY and emit a single REVISED ``tabu_search`` that fixes the candidate's weaknesses while keeping its useful ideas.
- Identify why the candidate underperforms.
- Fix those weaknesses with the smallest principled change you can.
"""
    parents_block = _format_indexed_parents([("Candidate", candidate_code, candidate_metrics), ("Elite", elite_code, elite_metrics)])
    return _build_prompt(operator_goal, parents_block=parents_block, problem=problem)


def repair_prompt(broken_code: str, error_log: str, parent_code: str | None = None, problem: str = "FJSP") -> str:
    operator_goal = f"""
The following ``tabu_search`` candidate failed to compile or evaluate. REPAIR it minimally so that it builds and runs. Keep its logical intent and correct the reported compilation or runtime error. For a timeout, check that each traversal reaches its stopping condition and that each loop has a bounded amount of work. If the parent code is provided below, you may pull small fragments from it to recover broken sections, but do NOT revert to the parent verbatim.

Compiler / runtime log (truncated):
```
{error_log[-1500:]}
```
"""
    parents = [("Broken Candidate", broken_code, None)]
    if parent_code:
        parents.append(("Parent (reference)", parent_code, None))
    return _build_prompt(operator_goal, parents_block=_format_indexed_parents(parents), problem=problem)


def memory_summary_prompt(
    previous_memory: str,
    population_entries: list[tuple[str, str, dict | None, str]],
    generation: int,
    problem: str = "FJSP",
) -> str:
    """Build the periodic evidence-synthesis prompt used as evolution memory."""
    candidates = []
    for label, code, metrics, lineage in population_entries:
        candidates.append(
            _format_parent_block(label, code, metrics)
            + f"lineage/change source: {lineage or '(unknown)'}\n"
        )
    previous = previous_memory.strip() or "(No earlier memory; derive the first evidence summary.)"
    goal = f"""
Generation {generation} has completed a forced 90-second evaluation pass over the selected
elites and instance champions. Build a concise cumulative memory for later variation calls.
Use only the supplied 90-second evaluation evidence. Compare candidates against available
parents and the rest of the evaluated set. Treat a mechanism as stable only when the evidence
is broad and consistent; do not infer causality from one strong but confounded candidate.

Return plain Markdown with exactly these sections:
## Stable cross-instance findings
## Instance- or regime-specific findings
## Ineffective or harmful findings
## Guidance for future variation

For every claim, name the candidate(s), concrete code mechanism or change, and supporting
90-second per-instance or aggregate metric. Distinguish evidence-backed conclusions from
hypotheses. Preserve still-supported knowledge from the previous memory, revise claims
contradicted by this pass, and remove vague or obsolete advice. Keep the result under 1800
words. Do not emit C++ code and do not discuss quick evaluation.
"""
    return _compose(
        _section("Problem", f"Analyse {str(problem or 'FJSP').upper()} tabu-search heuristics."),
        _section("Memory Synthesis Goal", goal),
        _section("Previous Cumulative Memory", previous),
        _section("Fresh Forced-Evaluation Evidence", "\n".join(candidates)),
    )


INIT_OPERATORS = ("i1",)
CROSSOVER_OPERATORS = ("e1", "e2", "e1_elite")
MEMORY_MUTATION_OPERATORS = ("mm1", "mm2", "mm3")
MUTATION_OPERATORS = (
    "m1", "m2", "m3", "m4", "m5", "m6", "eoh-m1", "eoh-m2",
) + MEMORY_MUTATION_OPERATORS
ALL_VARIATION_OPERATORS = CROSSOVER_OPERATORS + MUTATION_OPERATORS

DEFAULT_OPERATOR_WEIGHTS: dict[str, float] = {
    "e1": 1.0,
    "e2": 1.0,
    "e1_elite": 1.0,
    "m1": 1.2,
    "m2": 1.0,
    "m3": 1.2,
    "m4": 0.8,
    "m5": 1.0,
    "m6": 0.8,
    "eoh-m1": 1.0,
    "eoh-m2": 1.0,
    "mm1": 1.0,
    "mm2": 1.0,
    "mm3": 1.0,
}
