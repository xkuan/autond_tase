void tabu_search(Solution& sol, const std::vector<Block>& blocks, SearchState& state) {
    struct Candidate {
        bool cross_machine = false;
        Move move;
        int op = 0;
        int machine = 0;
        int pos = 0;
        int duration = 0;
    };

    std::vector<Candidate> candidates;
    int best_neighbor_makespan = std::numeric_limits<int>::max();

    auto update_candidate = [&](int est, const Candidate& cand) {
        if (est < best_neighbor_makespan) {
            best_neighbor_makespan = est;
            candidates.clear();
            candidates.push_back(cand);
        } else if (est == best_neighbor_makespan) {
            candidates.push_back(cand);
        }
    };

    auto consider = [&](const Move& move) {
        if (!is_feasible(sol, move) || is_tabu(sol, move, state)) return;
        update_candidate(estimate_move(sol, move), Candidate{false, move});
    };

    auto consider_cross_machine = [&](int op, const MachineOption& option, int pos) {
        int r_op = 0;
        int jp = sol.getJobPred(op);
        if (jp) r_op = sol.getEndTime(jp);
        if (pos > 1) r_op = std::max(r_op, sol.getEndTime(sol.machine_sequence[option.machine][pos - 1]));
        int q_op = 0;
        int js = sol.getJobSucc(op);
        if (js) q_op = sol.op_q_value[js];
        if (pos <= sol.machine_op_count[option.machine]) q_op = std::max(q_op, sol.op_q_value[sol.machine_sequence[option.machine][pos]]);
        int estimate = r_op + option.processing_time + q_op;
        int old_mp = sol.getMachPred(op), old_ms = sol.getMachSucc(op);
        if (old_mp && old_ms) estimate = std::max(estimate, sol.getEndTime(old_mp) + sol.op_q_value[old_ms]);
        update_candidate(estimate, Candidate{true, {}, op, option.machine, pos, option.processing_time});
    };

    for (const auto& block : blocks) {
        if (block.length() <= 1) continue;
        int machine = block.machine;
        int first_op = sol.machine_sequence[machine][block.start_pos];
        for (int p = block.start_pos + 1; p <= block.end_pos; ++p) {
            int v = sol.machine_sequence[machine][p];
            consider({machine, first_op, v, false});
            consider({machine, first_op, v, true});
        }
    }

    for (const auto& block : blocks) {
        if (block.length() <= 1) continue;
        int machine = block.machine;
        int last_op = sol.machine_sequence[machine][block.end_pos];
        for (int p = block.start_pos; p < block.end_pos; ++p) {
            int u = sol.machine_sequence[machine][p];
            consider({machine, u, last_op, false});
            consider({machine, u, last_op, true});
        }
    }

    for (const auto& block : blocks) {
        int machine = block.machine;
        int first_op = sol.machine_sequence[machine][block.start_pos];
        for (int p = block.end_pos + 1; p <= sol.machine_op_count[machine]; ++p) {
            consider({machine, first_op, sol.machine_sequence[machine][p], false});
        }
    }

    for (const auto& block : blocks) {
        if (block.start_pos == 1) continue;
        int machine = block.machine;
        int last_op = sol.machine_sequence[machine][block.end_pos];
        for (int p = 1; p < block.start_pos; ++p) {
            consider({machine, sol.machine_sequence[machine][p], last_op, true});
        }
    }

    const Instance& inst = *sol.instance;
    for (const auto& block : blocks) {
        int old_machine = block.machine;
        for (int p = block.start_pos; p <= block.end_pos; ++p) {
            int op = sol.machine_sequence[old_machine][p];
            if (inst.options[op].size() <= 1) continue;
            for (const auto& option : inst.options[op]) {
                if (option.machine == old_machine) continue;
                int lb = 1, ub = sol.machine_op_count[option.machine] + 1;
                int job = inst.op_job[op], idx = inst.op_index_in_job[op];
                for (int pos = 1; pos <= sol.machine_op_count[option.machine]; ++pos) {
                    int other = sol.machine_sequence[option.machine][pos];
                    if (inst.op_job[other] != job) continue;
                    if (inst.op_index_in_job[other] < idx) lb = std::max(lb, pos + 1);
                    if (inst.op_index_in_job[other] > idx) ub = std::min(ub, pos);
                }
                for (int pos = lb; pos <= ub; ++pos) consider_cross_machine(op, option, pos);
            }
        }
    }

    if (candidates.empty()) {
        random_move(sol, state, 2, true);
    } else {
        const Candidate& chosen = candidates[state.random_int((int)candidates.size()) - 1];
        if (chosen.cross_machine) {
            try_cross_machine_move(sol, &state, chosen.op, chosen.machine, chosen.pos, chosen.duration);
        } else {
            apply_move(sol, chosen.move, state);
        }
    }
}
