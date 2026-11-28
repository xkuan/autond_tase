#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace std;

static constexpr int HASH_LEN = 1 << 24;

struct Move {
    int machine = 0;
    int u = 0;
    int v = 0;
    bool backward = false; // false: put u after v; true: put v before u
};

struct Block {
    int machine = 0;
    int start_pos = 0;
    int end_pos = 0;
    int length() const { return end_pos - start_pos + 1; }
};

struct MachineOption {
    int machine = 0;
    int processing_time = 0;
};

struct Instance {
    int N = 0;
    int M = 0;
    int total_operations = 0;
    vector<int> job_op_count;
    vector<int> op_job;
    vector<int> op_index_in_job;
    vector<int> job_predecessor;
    vector<int> job_successor;
    vector<vector<MachineOption>> options;

    int processing_time_on(int op, int machine) const {
        for (const auto& option : options[op]) {
            if (option.machine == machine) return option.processing_time;
        }
        return -1;
    }
};

struct Solution {
    const Instance* instance = nullptr;
    int makespan = 0;
    vector<vector<int>> machine_sequence; // 1-based machine and position
    vector<int> machine_op_count;
    vector<int> op_machine;
    vector<int> op_processing_time;
    vector<int> op_start_time;
    vector<int> op_q_value;
    vector<int> op_pos_on_mach;
    vector<int> makespan_tail_ops;

    explicit Solution(const Instance* inst = nullptr) { if (inst) reset(inst); }

    void reset(const Instance* inst) {
        instance = inst;
        int O = inst->total_operations;
        machine_sequence.assign(inst->M + 1, vector<int>(O + 1, 0));
        machine_op_count.assign(inst->M + 1, 0);
        op_machine.assign(O + 1, 0);
        op_processing_time.assign(O + 1, 0);
        op_start_time.assign(O + 1, 0);
        op_q_value.assign(O + 1, 0);
        op_pos_on_mach.assign(O + 1, 0);
        makespan_tail_ops.clear();
        makespan = 0;
    }

    int getEndTime(int op) const {
        return op == 0 ? 0 : op_start_time[op] + op_processing_time[op];
    }
    int getMachPred(int op) const {
        if (op == 0) return 0;
        int pos = op_pos_on_mach[op];
        return pos <= 1 ? 0 : machine_sequence[op_machine[op]][pos - 1];
    }
    int getMachSucc(int op) const {
        if (op == 0) return 0;
        int m = op_machine[op], pos = op_pos_on_mach[op];
        return pos >= machine_op_count[m] ? 0 : machine_sequence[m][pos + 1];
    }
    int getJobPred(int op) const { return op == 0 ? 0 : instance->job_predecessor[op]; }
    int getJobSucc(int op) const { return op == 0 ? 0 : instance->job_successor[op]; }
};

struct SearchState {
    vector<vector<uint32_t>> edge_hash1, edge_hash2, edge_hash3;
    vector<int> tabu1, tabu2, tabu3;
    int sol_hash1 = 0, sol_hash2 = 0, sol_hash3 = 0;
    int iteration = 0;
    int tabu_tenure = 10;
    mt19937 rng;

    explicit SearchState(int operations, unsigned seed)
        : edge_hash1(operations + 1, vector<uint32_t>(operations + 1, 0)),
          edge_hash2(operations + 1, vector<uint32_t>(operations + 1, 0)),
          edge_hash3(operations + 1, vector<uint32_t>(operations + 1, 0)),
          tabu1(HASH_LEN, 0), tabu2(HASH_LEN, 0), tabu3(HASH_LEN, 0), rng(seed) {}

    int random_int(int n) {
        if (n <= 0) throw invalid_argument("random_int requires n > 0");
        uniform_int_distribution<int> dist(1, n);
        return dist(rng);
    }
    void clear_tabu() {
        fill(tabu1.begin(), tabu1.end(), 0);
        fill(tabu2.begin(), tabu2.end(), 0);
        fill(tabu3.begin(), tabu3.end(), 0);
    }
};

void read_data(Instance& inst, const string& in_file) {
    ifstream in(in_file);
    if (!in) throw runtime_error("Cannot open file: " + in_file);

    string header;
    do {
        if (!getline(in, header)) throw runtime_error("Invalid FJSP header in: " + in_file);
    } while (header.find_first_not_of(" \t\r\n") == string::npos);

    istringstream header_stream(header);
    if (!(header_stream >> inst.N >> inst.M) || inst.N <= 0 || inst.M <= 0)
        throw runtime_error("Invalid FJSP header in: " + in_file);

    inst.job_op_count.assign(inst.N + 1, 0);
    vector<vector<vector<MachineOption>>> temp(inst.N + 1);
    inst.total_operations = 0;

    for (int j = 1; j <= inst.N; ++j) {
        int op_count;
        if (!(in >> op_count) || op_count <= 0) throw runtime_error("Invalid operation count");
        inst.job_op_count[j] = op_count;
        inst.total_operations += op_count;
        temp[j].resize(op_count + 1);
        for (int k = 1; k <= op_count; ++k) {
            int option_count;
            if (!(in >> option_count) || option_count <= 0) throw runtime_error("Invalid machine option count");
            for (int t = 0; t < option_count; ++t) {
                int machine, duration;
                if (!(in >> machine >> duration)) throw runtime_error("Unexpected end of FJSP data");
                if (machine < 1 || machine > inst.M || duration < 0)
                    throw runtime_error("Invalid machine option");
                temp[j][k].push_back({machine, duration});
            }
        }
    }

    int O = inst.total_operations;
    inst.op_job.assign(O + 1, 0);
    inst.op_index_in_job.assign(O + 1, 0);
    inst.job_predecessor.assign(O + 1, 0);
    inst.job_successor.assign(O + 1, 0);
    inst.options.assign(O + 1, {});

    int op = 0;
    for (int j = 1; j <= inst.N; ++j) {
        int first = op + 1;
        for (int k = 1; k <= inst.job_op_count[j]; ++k) {
            ++op;
            inst.op_job[op] = j;
            inst.op_index_in_job[op] = k;
            inst.options[op] = temp[j][k];
            inst.job_predecessor[op] = (k == 1 ? 0 : op - 1);
            inst.job_successor[op] = (k == inst.job_op_count[j] ? 0 : op + 1);
        }
        (void)first;
    }
}

bool recalculate_schedule(Solution& sol) {
    const Instance& inst = *sol.instance;
    int O = inst.total_operations;
    fill(sol.op_start_time.begin(), sol.op_start_time.end(), 0);
    vector<int> ready(O + 1, 0);
    queue<int> q;
    for (int op = 1; op <= O; ++op) {
        if (sol.getJobPred(op) == 0) ++ready[op];
        if (sol.getMachPred(op) == 0) ++ready[op];
        if (ready[op] == 2) q.push(op);
    }
    int processed = 0;
    while (!q.empty()) {
        int op = q.front(); q.pop();
        ++processed;
        sol.op_start_time[op] = max(sol.getEndTime(sol.getJobPred(op)), sol.getEndTime(sol.getMachPred(op)));
        int js = sol.getJobSucc(op), ms = sol.getMachSucc(op);
        if (js && ++ready[js] == 2) q.push(js);
        if (ms && ++ready[ms] == 2) q.push(ms);
    }
    if (processed != O) return false;

    sol.makespan = 0;
    sol.makespan_tail_ops.clear();
    for (int m = 1; m <= inst.M; ++m) {
        if (sol.machine_op_count[m] == 0) continue;
        int op = sol.machine_sequence[m][sol.machine_op_count[m]];
        int completion = sol.getEndTime(op);
        if (completion > sol.makespan) {
            sol.makespan = completion;
            sol.makespan_tail_ops.assign(1, op);
        } else if (completion == sol.makespan) {
            sol.makespan_tail_ops.push_back(op);
        }
    }
    return true;
}

void random_initialize(Solution& sol, SearchState& state) {
    const Instance& inst = *sol.instance;
    sol.reset(&inst);
    vector<int> next_op(inst.N + 1, 1);
    vector<int> job_start(inst.N + 1, 0);
    for (int j = 2; j <= inst.N; ++j) job_start[j] = job_start[j - 1] + inst.job_op_count[j - 1];

    for (int placed = 0; placed < inst.total_operations; ++placed) {
        int j = state.random_int(inst.N);
        while (next_op[j] > inst.job_op_count[j]) j = j % inst.N + 1;
        int op = job_start[j] + next_op[j]++;
        const auto& options = inst.options[op];
        const auto& selected = options[state.random_int((int)options.size()) - 1];
        int m = selected.machine;
        int pos = ++sol.machine_op_count[m];
        sol.machine_sequence[m][pos] = op;
        sol.op_machine[op] = m;
        sol.op_pos_on_mach[op] = pos;
        sol.op_processing_time[op] = selected.processing_time;
    }
    if (!recalculate_schedule(sol)) throw runtime_error("Initial FJSP schedule contains a cycle");

    uniform_int_distribution<uint32_t> hash_dist(1, 100000);
    int O = inst.total_operations;
    for (int i = 1; i <= O; ++i) {
        for (int j = 1; j <= O; ++j) {
            if (i == j) continue;
            state.edge_hash1[i][j] = hash_dist(state.rng);
            state.edge_hash2[i][j] = hash_dist(state.rng);
            state.edge_hash3[i][j] = hash_dist(state.rng);
        }
    }
    state.clear_tabu();
}

int normalize_hash(long long value) {
    value %= HASH_LEN;
    if (value < 0) value += HASH_LEN;
    return (int)value;
}

void recompute_solution_hash(const Solution& sol, SearchState& state, bool mark = true) {
    long long h1 = 0, h2 = 0, h3 = 0;
    for (int m = 1; m <= sol.instance->M; ++m) {
        for (int p = 1; p < sol.machine_op_count[m]; ++p) {
            int a = sol.machine_sequence[m][p], b = sol.machine_sequence[m][p + 1];
            h1 += state.edge_hash1[a][b]; h2 += state.edge_hash2[a][b]; h3 += state.edge_hash3[a][b];
        }
    }
    state.sol_hash1 = normalize_hash(h1);
    state.sol_hash2 = normalize_hash(h2);
    state.sol_hash3 = normalize_hash(h3);
    if (mark) {
        int stamp = state.iteration + 1;
        state.tabu1[state.sol_hash1] = stamp;
        state.tabu2[state.sol_hash2] = stamp;
        state.tabu3[state.sol_hash3] = stamp;
    }
}

vector<Block> calculate_blocks(const Solution& sol) {
    int O = sol.instance->total_operations;
    vector<char> critical(O + 1, 0);
    queue<int> q;
    for (int op : sol.makespan_tail_ops) q.push(op);
    while (!q.empty()) {
        int op = q.front(); q.pop();
        if (critical[op]) continue;
        critical[op] = 1;
        int mp = sol.getMachPred(op), jp = sol.getJobPred(op);
        if (mp && sol.op_start_time[op] == sol.getEndTime(mp)) q.push(mp);
        if (jp && sol.op_start_time[op] == sol.getEndTime(jp)) q.push(jp);
    }

    vector<Block> blocks;
    for (int m = 1; m <= sol.instance->M; ++m) {
        int p = 1;
        while (p <= sol.machine_op_count[m]) {
            if (!critical[sol.machine_sequence[m][p]]) { ++p; continue; }
            int begin = p;
            while (p <= sol.machine_op_count[m] && critical[sol.machine_sequence[m][p]]) ++p;
            blocks.push_back({m, begin, p - 1});
        }
    }
    return blocks;
}

void calculate_q_value(Solution& sol) {
    int O = sol.instance->total_operations;
    fill(sol.op_q_value.begin(), sol.op_q_value.end(), 0);
    vector<int> ready(O + 1, 0);
    queue<int> q;
    for (int op = 1; op <= O; ++op) {
        if (sol.getJobSucc(op) == 0) ++ready[op];
        if (sol.getMachSucc(op) == 0) ++ready[op];
        if (ready[op] == 2) q.push(op);
    }
    while (!q.empty()) {
        int op = q.front(); q.pop();
        sol.op_q_value[op] = sol.op_processing_time[op] + max(sol.op_q_value[sol.getJobSucc(op)], sol.op_q_value[sol.getMachSucc(op)]);
        int jp = sol.getJobPred(op), mp = sol.getMachPred(op);
        if (jp && ++ready[jp] == 2) q.push(jp);
        if (mp && ++ready[mp] == 2) q.push(mp);
    }
}

bool would_violate_job_order(const Solution& sol, const Move& move) {
    int pu = sol.op_pos_on_mach[move.u], pv = sol.op_pos_on_mach[move.v];
    const Instance& inst = *sol.instance;
    if (move.backward) {
        int job = inst.op_job[move.v], idx = inst.op_index_in_job[move.v];
        for (int p = pu; p < pv; ++p) {
            int op = sol.machine_sequence[move.machine][p];
            if (inst.op_job[op] == job && idx > inst.op_index_in_job[op]) return true;
        }
    } else {
        int job = inst.op_job[move.u], idx = inst.op_index_in_job[move.u];
        for (int p = pu + 1; p <= pv; ++p) {
            int op = sol.machine_sequence[move.machine][p];
            if (inst.op_job[op] == job && idx < inst.op_index_in_job[op]) return true;
        }
    }
    return false;
}

bool is_feasible(const Solution& sol, const Move& move) {
    if (move.u <= 0 || move.v <= 0 || move.machine <= 0) return false;
    if (sol.op_machine[move.u] != move.machine || sol.op_machine[move.v] != move.machine) return false;
    if (sol.op_pos_on_mach[move.u] >= sol.op_pos_on_mach[move.v]) return false;
    if (would_violate_job_order(sol, move)) return false;
    if (!move.backward)
        return sol.op_q_value[move.v] >= sol.op_q_value[sol.getJobSucc(move.u)];
    return sol.getEndTime(move.u) >= sol.getEndTime(sol.getJobPred(move.v));
}

tuple<int,int,int> calculate_hash_value(const Solution& sol, const Move& move, const SearchState& state) {
    int u = move.u, v = move.v;
    int mpu = sol.getMachPred(u), msu = sol.getMachSucc(u);
    int mpv = sol.getMachPred(v), msv = sol.getMachSucc(v);
    long long h1, h2, h3;
    if (!move.backward) {
        h1 = (long long)state.sol_hash1 + state.edge_hash1[mpu][msu] + state.edge_hash1[v][u] + state.edge_hash1[u][msv]
             - state.edge_hash1[mpu][u] - state.edge_hash1[u][msu] - state.edge_hash1[v][msv];
        h2 = (long long)state.sol_hash2 + state.edge_hash2[mpu][msu] + state.edge_hash2[v][u] + state.edge_hash2[u][msv]
             - state.edge_hash2[mpu][u] - state.edge_hash2[u][msu] - state.edge_hash2[v][msv];
        h3 = (long long)state.sol_hash3 + state.edge_hash3[mpu][msu] + state.edge_hash3[v][u] + state.edge_hash3[u][msv]
             - state.edge_hash3[mpu][u] - state.edge_hash3[u][msu] - state.edge_hash3[v][msv];
    } else {
        h1 = (long long)state.sol_hash1 + state.edge_hash1[mpu][v] + state.edge_hash1[v][u] + state.edge_hash1[mpv][msv]
             - state.edge_hash1[mpu][u] - state.edge_hash1[mpv][v] - state.edge_hash1[v][msv];
        h2 = (long long)state.sol_hash2 + state.edge_hash2[mpu][v] + state.edge_hash2[v][u] + state.edge_hash2[mpv][msv]
             - state.edge_hash2[mpu][u] - state.edge_hash2[mpv][v] - state.edge_hash2[v][msv];
        h3 = (long long)state.sol_hash3 + state.edge_hash3[mpu][v] + state.edge_hash3[v][u] + state.edge_hash3[mpv][msv]
             - state.edge_hash3[mpu][u] - state.edge_hash3[mpv][v] - state.edge_hash3[v][msv];
    }
    return {normalize_hash(h1), normalize_hash(h2), normalize_hash(h3)};
}

bool is_tabu(const Solution& sol, const Move& move, SearchState& state) {
    auto [h1,h2,h3] = calculate_hash_value(sol, move, state);
    int now = state.iteration + 1;
    bool tabu = state.tabu1[h1] > 0 && now - state.tabu1[h1] < state.tabu_tenure &&
                state.tabu2[h2] > 0 && now - state.tabu2[h2] < state.tabu_tenure &&
                state.tabu3[h3] > 0 && now - state.tabu3[h3] < state.tabu_tenure;
    if (!tabu) state.tabu1[h1] = state.tabu2[h2] = state.tabu3[h3] = now;
    return tabu;
}

bool apply_move(Solution& sol, const Move& move, SearchState& state) {
    int m = move.machine;
    int pu = sol.op_pos_on_mach[move.u], pv = sol.op_pos_on_mach[move.v];
    if (pu >= pv || would_violate_job_order(sol, move)) return false;
    if (move.backward) {
        int moved = move.v;
        for (int p = pv; p > pu; --p) {
            sol.machine_sequence[m][p] = sol.machine_sequence[m][p - 1];
            sol.op_pos_on_mach[sol.machine_sequence[m][p]] = p;
        }
        sol.machine_sequence[m][pu] = moved;
        sol.op_pos_on_mach[moved] = pu;
    } else {
        int moved = move.u;
        for (int p = pu; p < pv; ++p) {
            sol.machine_sequence[m][p] = sol.machine_sequence[m][p + 1];
            sol.op_pos_on_mach[sol.machine_sequence[m][p]] = p;
        }
        sol.machine_sequence[m][pv] = moved;
        sol.op_pos_on_mach[moved] = pv;
    }
    if (!recalculate_schedule(sol)) throw runtime_error("A supposedly feasible same-machine move created a cycle");
    recompute_solution_hash(sol, state, true);
    return true;
}

int estimate_move(const Solution& sol, const Move& mv) {
    int m = mv.machine, u = mv.u, v = mv.v;
    int pu = sol.op_pos_on_mach[u], pv = sol.op_pos_on_mach[v];
    int len = pv - pu + 1;
    vector<int> head(len + 2, 0), tail(len + 2, 0);
    int estimate = 0;

    if (!mv.backward) {
        for (int k = 1; k <= len - 1; ++k) {
            int w = sol.machine_sequence[m][pu + k];
            if (k == 1) head[k] = max(sol.getEndTime(sol.getJobPred(w)), sol.getEndTime(sol.getMachPred(u)));
            else head[k] = max(sol.getEndTime(sol.getJobPred(w)), head[k - 1] + sol.op_processing_time[sol.machine_sequence[m][pu + k - 1]]);
        }
        head[len] = max(sol.getEndTime(sol.getJobPred(u)), head[len - 1] + sol.op_processing_time[v]);
        tail[len] = sol.op_processing_time[u] + max(sol.op_q_value[sol.getJobSucc(u)], sol.op_q_value[sol.getMachSucc(v)]);
        for (int k = len - 1; k >= 1; --k) {
            int w = sol.machine_sequence[m][pu + k];
            tail[k] = sol.op_processing_time[w] + max(sol.op_q_value[sol.getJobSucc(w)], tail[k + 1]);
        }
    } else {
        head[1] = max(sol.getEndTime(sol.getJobPred(v)), sol.getEndTime(sol.getMachPred(u)));
        head[2] = max(sol.getEndTime(sol.getJobPred(u)), head[1] + sol.op_processing_time[v]);
        for (int k = 3; k <= len; ++k) {
            int w = sol.machine_sequence[m][pu + k - 2];
            head[k] = max(sol.getEndTime(sol.getJobPred(w)), head[k - 1] + sol.op_processing_time[sol.machine_sequence[m][pu + k - 3]]);
        }
        int last = sol.machine_sequence[m][pv - 1];
        tail[len] = sol.op_processing_time[last] + max(sol.op_q_value[sol.getJobSucc(last)], sol.op_q_value[sol.getMachSucc(v)]);
        for (int k = len - 1; k >= 2; --k) {
            int w = sol.machine_sequence[m][pu + k - 2];
            tail[k] = sol.op_processing_time[w] + max(sol.op_q_value[sol.getJobSucc(w)], tail[k + 1]);
        }
        tail[1] = sol.op_processing_time[v] + max(sol.op_q_value[sol.getJobSucc(v)], tail[2]);
    }
    for (int k = 1; k <= len; ++k) estimate = max(estimate, head[k] + tail[k]);
    return estimate;
}

bool try_cross_machine_move(Solution& sol, SearchState* state, int op, int new_machine, int insert_pos, int new_time) {
    Solution backup = sol;
    int old_machine = sol.op_machine[op], old_pos = sol.op_pos_on_mach[op];
    for (int p = old_pos; p < sol.machine_op_count[old_machine]; ++p) {
        sol.machine_sequence[old_machine][p] = sol.machine_sequence[old_machine][p + 1];
        sol.op_pos_on_mach[sol.machine_sequence[old_machine][p]] = p;
    }
    --sol.machine_op_count[old_machine];
    insert_pos = max(1, min(insert_pos, sol.machine_op_count[new_machine] + 1));
    ++sol.machine_op_count[new_machine];
    for (int p = sol.machine_op_count[new_machine]; p > insert_pos; --p) {
        sol.machine_sequence[new_machine][p] = sol.machine_sequence[new_machine][p - 1];
        sol.op_pos_on_mach[sol.machine_sequence[new_machine][p]] = p;
    }
    sol.machine_sequence[new_machine][insert_pos] = op;
    sol.op_machine[op] = new_machine;
    sol.op_pos_on_mach[op] = insert_pos;
    sol.op_processing_time[op] = new_time;
    if (!recalculate_schedule(sol)) { sol = std::move(backup); return false; }
    if (state) recompute_solution_hash(sol, *state, true);
    return true;
}

bool random_cross_machine_perturbation(Solution& sol, SearchState& state) {
    const Instance& inst = *sol.instance;
    for (int attempt = 0; attempt < 30; ++attempt) {
        int op = state.random_int(inst.total_operations);
        vector<MachineOption> alternatives;
        for (const auto& option : inst.options[op]) if (option.machine != sol.op_machine[op]) alternatives.push_back(option);
        if (alternatives.empty()) continue;
        const auto& option = alternatives[state.random_int((int)alternatives.size()) - 1];
        int lb = 1, ub = sol.machine_op_count[option.machine] + 1;
        int job = inst.op_job[op], idx = inst.op_index_in_job[op];
        for (int p = 1; p <= sol.machine_op_count[option.machine]; ++p) {
            int other = sol.machine_sequence[option.machine][p];
            if (inst.op_job[other] != job) continue;
            if (inst.op_index_in_job[other] < idx) lb = max(lb, p + 1);
            if (inst.op_index_in_job[other] > idx) ub = min(ub, p);
        }
        if (lb > ub) continue;
        int pos = lb + state.random_int(ub - lb + 1) - 1;
        if (try_cross_machine_move(sol, &state, op, option.machine, pos, option.processing_time)) return true;
    }
    return false;
}

void random_move(Solution& sol, SearchState& state, int steps, bool allow_cross_machine) {
    for (int step = 0; step < steps; ++step) {
        if (allow_cross_machine && state.random_int(100) <= 30 && random_cross_machine_perturbation(sol, state)) continue;
        auto blocks = calculate_blocks(sol);
        calculate_q_value(sol);
        vector<Move> moves;
        for (const auto& block : blocks) {
            if (block.length() <= 1) continue;
            int m = block.machine;
            int first = sol.machine_sequence[m][block.start_pos];
            int last = sol.machine_sequence[m][block.end_pos];
            for (int p = block.start_pos + 1; p <= block.end_pos; ++p) {
                int v = sol.machine_sequence[m][p];
                Move a{m, first, v, false}, b{m, first, v, true};
                if (is_feasible(sol, a)) moves.push_back(a);
                if (is_feasible(sol, b)) moves.push_back(b);
            }
            for (int p = block.start_pos; p < block.end_pos; ++p) {
                int u = sol.machine_sequence[m][p];
                Move a{m, u, last, false}, b{m, u, last, true};
                if (is_feasible(sol, a)) moves.push_back(a);
                if (is_feasible(sol, b)) moves.push_back(b);
            }
        }
        if (moves.empty()) break;
        apply_move(sol, moves[state.random_int((int)moves.size()) - 1], state);
    }
}

// ===== BEGIN LLM EDIT REGION =====

void tabu_search(Solution& sol, const vector<Block>& blocks, SearchState& state) {
    struct Candidate {
        bool cross_machine = false;
        Move move;
        int op = 0;
        int machine = 0;
        int pos = 0;
        int duration = 0;
    };
    vector<Candidate> candidates;
    int best_estimate = numeric_limits<int>::max();
    auto consider = [&](const Move& move) {
        if (!is_feasible(sol, move) || is_tabu(sol, move, state)) return;
        int estimate = estimate_move(sol, move);
        if (estimate < best_estimate) {
            best_estimate = estimate;
            candidates.assign(1, Candidate{false, move});
        } else if (estimate == best_estimate) {
            candidates.push_back(Candidate{false, move});
        }
    };
    auto consider_cross_machine = [&](int op, const MachineOption& option, int pos) {
        int r_op = 0;
        int jp = sol.getJobPred(op);
        if (jp) r_op = sol.getEndTime(jp);
        if (pos > 1) {
            int mp = sol.machine_sequence[option.machine][pos - 1];
            r_op = max(r_op, sol.getEndTime(mp));
        }

        int q_op = 0;
        int js = sol.getJobSucc(op);
        if (js) q_op = sol.op_q_value[js];
        if (pos <= sol.machine_op_count[option.machine]) {
            int ms = sol.machine_sequence[option.machine][pos];
            q_op = max(q_op, sol.op_q_value[ms]);
        }

        int estimate = r_op + option.processing_time + q_op;
        int old_mp = sol.getMachPred(op), old_ms = sol.getMachSucc(op);
        if (old_mp && old_ms) estimate = max(estimate, sol.getEndTime(old_mp) + sol.op_q_value[old_ms]);

        if (estimate < best_estimate) {
            best_estimate = estimate;
            candidates.assign(1, Candidate{true, {}, op, option.machine, pos, option.processing_time});
        } else if (estimate == best_estimate) {
            candidates.push_back(Candidate{true, {}, op, option.machine, pos, option.processing_time});
        }
    };

    // N7-style moves changing the block head.
    for (const auto& block : blocks) {
        if (block.length() <= 1) continue;
        int m = block.machine;
        int u = sol.machine_sequence[m][block.start_pos];
        for (int p = block.start_pos + 1; p <= block.end_pos; ++p) {
            int v = sol.machine_sequence[m][p];
            consider({m, u, v, false});
            consider({m, u, v, true});
        }
    }

    // N7-style moves changing the block tail.
    for (const auto& block : blocks) {
        if (block.length() <= 1) continue;
        int m = block.machine;
        int v = sol.machine_sequence[m][block.end_pos];
        for (int p = block.start_pos; p < block.end_pos; ++p) {
            int u = sol.machine_sequence[m][p];
            consider({m, u, v, false});
            consider({m, u, v, true});
        }
    }

    // N8-style: move block head after an operation following the block.
    for (const auto& block : blocks) {
        int m = block.machine;
        int u = sol.machine_sequence[m][block.start_pos];
        for (int p = block.end_pos + 1; p <= sol.machine_op_count[m]; ++p)
            consider({m, u, sol.machine_sequence[m][p], false});
    }

    // N8-style: move block tail before an operation preceding the block.
    for (const auto& block : blocks) {
        int m = block.machine;
        int v = sol.machine_sequence[m][block.end_pos];
        for (int p = 1; p < block.start_pos; ++p)
            consider({m, sol.machine_sequence[m][p], v, true});
    }

    // Flexible-job-shop moves: reassign critical-block operations to an alternative machine.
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
                    if (inst.op_index_in_job[other] < idx) lb = max(lb, pos + 1);
                    if (inst.op_index_in_job[other] > idx) ub = min(ub, pos);
                }
                for (int pos = lb; pos <= ub; ++pos) consider_cross_machine(op, option, pos);
            }
        }
    }

    if (candidates.empty()) random_move(sol, state, 2, false);
    else {
        const Candidate& candidate = candidates[state.random_int((int)candidates.size()) - 1];
        if (candidate.cross_machine)
            try_cross_machine_move(sol, &state, candidate.op, candidate.machine, candidate.pos, candidate.duration);
        else
            apply_move(sol, candidate.move, state);
    }
}

// ===== END LLM EDIT REGION =====

bool check_feasibility(const Solution& sol) {
    const Instance& inst = *sol.instance;
    vector<int> seen(inst.total_operations + 1, 0);
    for (int m = 1; m <= inst.M; ++m) {
        for (int p = 1; p <= sol.machine_op_count[m]; ++p) {
            int op = sol.machine_sequence[m][p];
            if (op < 1 || op > inst.total_operations || ++seen[op] != 1) return false;
            if (sol.op_machine[op] != m || sol.op_pos_on_mach[op] != p) return false;
            if (inst.processing_time_on(op, m) != sol.op_processing_time[op]) return false;
            if (p > 1 && sol.getEndTime(sol.machine_sequence[m][p - 1]) > sol.op_start_time[op]) return false;
        }
    }
    for (int op = 1; op <= inst.total_operations; ++op) {
        if (seen[op] != 1 || sol.op_start_time[op] < 0) return false;
        int jp = sol.getJobPred(op);
        if (jp && sol.getEndTime(jp) > sol.op_start_time[op]) return false;
    }
    Solution copy = sol;
    return recalculate_schedule(copy) && copy.makespan == sol.makespan;
}

bool best_cross_machine_kick(Solution& sol, SearchState& state, int rank) {
    struct Candidate { int makespan, op, machine, pos, duration; };
    const Instance& inst = *sol.instance;
    Solution elite = sol;
    vector<Candidate> candidates;
    for (int op = 1; op <= inst.total_operations; ++op) {
        for (const auto& option : inst.options[op]) {
            if (option.machine == elite.op_machine[op]) continue;
            for (int pos = 1; pos <= elite.machine_op_count[option.machine] + 1; ++pos) {
                Solution trial = elite;
                if (try_cross_machine_move(trial, nullptr, op, option.machine, pos, option.processing_time))
                    candidates.push_back({trial.makespan, op, option.machine, pos, option.processing_time});
            }
        }
    }
    if (candidates.empty()) return false;
    sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return tie(a.makespan,a.op,a.machine,a.pos) < tie(b.makespan,b.op,b.machine,b.pos);
    });
    const auto& c = candidates[rank % min<int>((int)candidates.size(), 64)];
    sol = elite;
    return try_cross_machine_move(sol, &state, c.op, c.machine, c.pos, c.duration);
}

void solve(const Instance& inst, Solution& sol, SearchState& state, int time_limit, int lower_bound) {
    const int minor_depth = 200;
    const int major_depth = 100000;
    const int elite_restart_depth = 20000;
    const int elite_jump_length = 6;

    Solution best_solution = sol;
    int best_makespan = sol.makespan;
    int best_iteration = 0;
    int no_improve = 0;
    int elite_kick_rank = 0;
    double best_time = 0.0;
    clock_t start = clock();
    recompute_solution_hash(sol, state, true);

    while ((double)(clock() - start) / CLOCKS_PER_SEC < time_limit && (lower_bound <= 0 || best_makespan > lower_bound)) {
        int sq = max(1, (int)sqrt((double)inst.total_operations));
        state.tabu_tenure = sq + state.random_int(sq + 1) - 1;
        auto blocks = calculate_blocks(sol);
        calculate_q_value(sol);
        tabu_search(sol, blocks, state);

        if (!check_feasibility(sol)) {
            sol = best_solution;
            ++no_improve;
            continue;
        }

        if (sol.makespan < best_makespan) {
            best_makespan = sol.makespan;
            best_solution = sol;
            best_iteration = state.iteration;
            best_time = (double)(clock() - start) / CLOCKS_PER_SEC;
            no_improve = 0;
        } else {
            ++no_improve;
            if (lower_bound > 0 && best_makespan <= lower_bound + 25 && no_improve % elite_restart_depth == 0) {
                sol = best_solution;
                if (!best_cross_machine_kick(sol, state, elite_kick_rank++))
                    random_move(sol, state, elite_jump_length, true);
            }
            if (no_improve % minor_depth == 0) random_move(sol, state, 2, false);
            if (no_improve >= major_depth) {
                sol = best_solution;
                random_move(sol, state, 10, true);
                no_improve = 0;
                state.clear_tabu();
                recompute_solution_hash(sol, state, true);
            }
        }
        ++state.iteration;
    }

    sol = best_solution;
    cout << best_makespan << " " << best_time << " " << best_iteration << " "
         << (check_feasibility(sol) ? 1 : 0) << '\n';
}

int main(int argc, char** argv) {
    string in_file = "mk10.txt";
    int lower_bound = 189;
    int time_limit = 90;
    unsigned seed = 0;

    if (argc == 5) {
        in_file = argv[1];
        lower_bound = atoi(argv[2]);
        time_limit = atoi(argv[3]);
        seed = (unsigned)strtoul(argv[4], nullptr, 10);
    } else if (argc != 1) {
        cerr << "Usage: ./FJSP_new <instance> <lower_bound> <time_limit> <seed>\n";
        return 1;
    }

    try {
        Instance inst;
        read_data(inst, in_file);
        Solution sol(&inst);
        SearchState state(inst.total_operations, seed);
        random_initialize(sol, state);
        cout << in_file << " ";
        cout << fixed << setprecision(3);
        solve(inst, sol, state, time_limit, lower_bound);
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << '\n';
        return 1;
    }
    return 0;
}
