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
    const int N = sol.instance->N;

    auto consider_move = [&](const Move& mv) {
        if (!is_tabu(sol, mv, state)) {
            update_candidate(Estimate_Move(sol, mv), mv);
        }
    };

    // Use the same shared sufficient condition as N5/N6/N7.
    auto try_n8_move = [&](Move mv) {
        if (!is_feasible(sol, mv)) return;
        // Adjacent forward/backward insertions produce the same swap.
        if (sol.op_pos_on_mach[mv.v] == sol.op_pos_on_mach[mv.u] + 1) {
            mv.backward = true;
        }
        consider_move(mv);
    };

    for (const auto& block : blocks) {
        const int machine = block.machine;
        const int first = sol.machine_sequence[machine][block.start_pos];
        const int last = sol.machine_sequence[machine][block.end_pos];

        // N7 within-block insertions. Section 3.3 clipping only removes
        // moves involving an inner operation at the first/last path end.
        // Moving one block endpoint past the other can change BOTH ends.
        for (int pos = block.start_pos + 1; pos <= block.end_pos; ++pos) {
            const int v = sol.machine_sequence[machine][pos];
            try_n8_move({machine, first, v, true});
            if (pos > block.start_pos + 1) {
                try_n8_move({machine, first, v, false});
            }
        }
        for (int pos = block.start_pos + 1; pos < block.end_pos; ++pos) {
            const int u = sol.machine_sequence[machine][pos];
            try_n8_move({machine, u, last, true});
            if (pos < block.end_pos - 1) {
                try_n8_move({machine, u, last, false});
            }
        }

        // Move the head and every inner operation after operations beyond
        // the block. For a singleton, the sole operation is both endpoints.
        const int right_source_end = block.length() == 1
            ? block.end_pos : block.end_pos - 1;
        for (int pos = block.start_pos; pos <= right_source_end; ++pos) {
            const int u = sol.machine_sequence[machine][pos];
            for (int target = block.end_pos + 1; target <= N; ++target) {
                try_n8_move({machine, u, sol.machine_sequence[machine][target], false});
            }
        }
        // Move the tail and every inner operation before operations ahead
        // of the block. No JobPred/JobSucc boundary clipping applies here.
        const int left_source_start = block.length() == 1
            ? block.start_pos : block.start_pos + 1;
        for (int pos = left_source_start; pos <= block.end_pos; ++pos) {
            const int v = sol.machine_sequence[machine][pos];
            for (int target = 1; target < block.start_pos; ++target) {
                try_n8_move({machine, sol.machine_sequence[machine][target], v, true});
            }
        }
    }

    if (candidates.empty()) {
        random_move(sol, state, 2);
    } else {
        apply_move(sol, candidates[random_int(candidates.size()) - 1], state);
    }
}
