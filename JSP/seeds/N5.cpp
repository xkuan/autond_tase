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

    auto try_move = [&](const Move& mv) {
        if (is_feasible(sol, mv) && !is_tabu(sol, mv, state)) {
            update_candidate(Estimate_Move(sol, mv), mv);
        }
    };

    for (const auto& block : blocks) {
        if (block.length() < 2) continue;
        const int machine = block.machine;
        const int first = sol.machine_sequence[machine][block.start_pos];
        const int last = sol.machine_sequence[machine][block.end_pos];
        // Blocks are tight chains from the union of critical paths. A chain
        // starting at time zero is a first block; one ending at Cmax is last.
        const bool allow_head = sol.op_start_time[first] > 0;
        const bool allow_tail = sol.getEndTime(last) < sol.makespan;
        if (allow_head) {
            try_move({machine, first,
                      sol.machine_sequence[machine][block.start_pos + 1], true});
        }
        // For length two the two end swaps are the same neighbor. Only
        // deduplicate after checking whether the head swap was permitted.
        if (allow_tail && (block.length() > 2 || !allow_head)) {
            try_move({machine,
                      sol.machine_sequence[machine][block.end_pos - 1], last, true});
        }
    }

    if (candidates.empty()) {
        random_move(sol, state, 2);
    } else {
        apply_move(sol, candidates[random_int(candidates.size()) - 1], state);
    }
}
