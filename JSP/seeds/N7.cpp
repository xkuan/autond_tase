void tabu_search(Solution& sol, const std::vector<Block>& blocks, SearchState& state) {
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

    // The head/tail inequalities are sufficient, not necessary. Accept
    // their fast positive result; otherwise test the complete graph after
    // insertion with Kahn's algorithm, without mutating the solution.
    std::vector<int> indegree(sol.instance->total_operations + 1);
    std::vector<int> queue;
    queue.reserve(sol.instance->total_operations);
    auto is_feasible_insertion = [&](const Move& mv) {
        if (is_feasible(sol, mv)) return true;
        const int N = sol.instance->N;
        const int O = sol.instance->total_operations;
        const int first_pos = sol.op_pos_on_mach[mv.u];
        const int last_pos = sol.op_pos_on_mach[mv.v];
        auto new_position = [&](int op) {
            const int old_pos = sol.op_pos_on_mach[op];
            if (sol.instance->op_machine_id[op] != mv.machine) return old_pos;
            if (mv.backward) {
                if (op == mv.v) return first_pos;
                if (old_pos >= first_pos && old_pos < last_pos) return old_pos + 1;
            } else {
                if (op == mv.u) return last_pos;
                if (old_pos > first_pos && old_pos <= last_pos) return old_pos - 1;
            }
            return old_pos;
        };
        auto machine_successor = [&](int op) {
            if (sol.instance->op_machine_id[op] != mv.machine) return sol.getMachSucc(op);
            const int pos = new_position(op) + 1;
            if (pos > N) return 0;
            if (mv.backward) {
                if (pos == first_pos) return mv.v;
                if (pos > first_pos && pos <= last_pos)
                    return sol.machine_sequence[mv.machine][pos - 1];
            } else {
                if (pos == last_pos) return mv.u;
                if (pos >= first_pos && pos < last_pos)
                    return sol.machine_sequence[mv.machine][pos + 1];
            }
            return sol.machine_sequence[mv.machine][pos];
        };
        queue.clear();
        for (int op = 1; op <= O; ++op) {
            indegree[op] = (sol.getJobPred(op) != 0) + (new_position(op) > 1);
            if (indegree[op] == 0) queue.push_back(op);
        }
        for (std::size_t head = 0; head < queue.size(); ++head) {
            const int op = queue[head];
            for (int next : {sol.getJobSucc(op), machine_successor(op)}) {
                if (next != 0 && --indegree[next] == 0) queue.push_back(next);
            }
        }
        return queue.size() == static_cast<std::size_t>(O);
    };

    auto try_complete_move = [&](Move mv) {
        if (!is_feasible_insertion(mv)) return;
        if (sol.op_pos_on_mach[mv.v] == sol.op_pos_on_mach[mv.u] + 1) mv.backward = true;
        if (!is_tabu(sol, mv, state)) update_candidate(Estimate_Move(sol, mv), mv);
    };

    // N7: N6 plus inserting the head/tail inside the block. Enumerate
    // all endpoint-involving insertions; do not clip non-improving moves.
    for (const auto& block : blocks) {
        if (block.length() < 2) continue;
        const int machine = block.machine;
        const int first = sol.machine_sequence[machine][block.start_pos];
        const int last = sol.machine_sequence[machine][block.end_pos];
        for (int pos = block.start_pos + 1; pos <= block.end_pos; ++pos) {
            const int v = sol.machine_sequence[machine][pos];
            try_complete_move({machine, first, v, true});
            if (pos > block.start_pos + 1) try_complete_move({machine, first, v, false});
        }
        // The endpoint pair was already enumerated above. Adjacent
        // forward/backward insertions produce one identical swap.
        for (int pos = block.start_pos + 1; pos < block.end_pos; ++pos) {
            const int u = sol.machine_sequence[machine][pos];
            try_complete_move({machine, u, last, true});
            if (pos < block.end_pos - 1) try_complete_move({machine, u, last, false});
        }
    }

    if (candidates.empty()) {
        random_move(sol, state, 2);
    } else {
        apply_move(sol, candidates[random_int(candidates.size()) - 1], state);
    }
}
