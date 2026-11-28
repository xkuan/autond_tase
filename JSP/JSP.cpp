#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

using namespace std;

static constexpr int HASH_LEN = 1 << 24;

struct Move {
    int machine;  		// machine on which the move is applied
    int u;        		// global ID of the former operation
    int v;        		// global ID of the latter operation
    bool backward;     	// false: put u after v, true: put v before u
};

struct Block {
    int machine;       	// machine on which this critical block lies
    int start_pos;     	// start position (on the machine sequence) of the block
    int end_pos;       	// end position (on the machine sequence) of the block
    int length() const { return end_pos - start_pos + 1; }  // number of operations in the block
};

struct Instance {
    int N = 0;                                  // number of jobs
    int M = 0;                                  // number of machines
    int total_operations = 0;
    std::vector<int> op_machine_id;             // machine ID for each operation (global index)
    std::vector<int> op_proc_time;              // processing time for each operation (global index)
    std::vector<int> job_predecessor;           // previous operation on the same job (0 if none)
    std::vector<int> job_successor;             // next operation on the same job (0 if none)
};

struct IntMatrix {
    int stride = 0;
    std::vector<int> data;

    void reset(int rows, int cols) {
        stride = cols;
        data.assign(rows * cols, 0);
    }

    int* operator[](int row) { return data.data() + row * stride; }
    const int* operator[](int row) const { return data.data() + row * stride; }
};

struct Solution {
    const Instance* instance = nullptr;  	    // pointer to the corresponding problem instance
    std::vector<int> makespan_tail_ops;    	    // operations that can appear at the end of critical paths
    int makespan = 0;                      	    // current makespan of this schedule
    IntMatrix machine_sequence;                 // 1-based machine and position

	std::vector<int> op_q_value;	            // remaining time from this operation to the end
	std::vector<int> op_start_time;             // start time of this operation on its machine
    std::vector<int> op_pos_on_mach;            // position index of this operation on its machine sequence (1-based)

    std::vector<int> machine_predecessor;          // per-operation adjacency, including zero sentinel
    std::vector<int> machine_successor;

    explicit Solution(const Instance* inst = nullptr) { if (inst) reset(inst); }

    void reset(const Instance* inst) {
        instance = inst;
        int O = inst->total_operations;
        machine_sequence.reset(inst->M + 1, inst->N + 1);
        op_q_value.assign(O + 1, 0);
        op_start_time.assign(O + 1, 0);
        op_pos_on_mach.assign(O + 1, 0);
        machine_predecessor.assign(O + 1, 0);
        machine_successor.assign(O + 1, 0);
        makespan_tail_ops.clear();
        makespan = 0;
    }


	// completion time
	int getEndTime(int op) const {
        if (op == 0) return 0;
        return op_start_time[op] + instance->op_proc_time[op];
    }

    // Cached adjacency is ready before any hash or graph traversal.
    int getMachPred(int i) const { return machine_predecessor[i]; }
    int getMachSucc(int i) const { return machine_successor[i]; }

    // Only the insertion segment and its neighboring endpoints can change.
    void refresh_machine_adjacency(int machine, int first, int last) {
        const int N = instance->N;
        for (int pos = std::max(1, first - 1); pos <= std::min(N, last + 1); ++pos) {
            const int op = machine_sequence[machine][pos];
            machine_predecessor[op] = pos == 1 ? 0 : machine_sequence[machine][pos - 1];
            machine_successor[op] = pos == N ? 0 : machine_sequence[machine][pos + 1];
        }
    }

	// previous operation on the job
	int getJobPred(int i) const {
        if (i == 0) return 0;
        return instance->job_predecessor[i];
    }

	// next operation on the job
	int getJobSucc(int i) const {
        if (i == 0) return 0;
        return instance->job_successor[i];
    }
};

// Parameters of the solution-level GA, independent of AutoND's code evolution.
struct GAConfig {
    int population_size = 32;
    int elite_size = 4;
    int tournament_size = 3;
    int local_search_steps = 50;
    int max_generations = 0; // zero: use the CPU budget only
    double crossover_rate = 0.9;
    double mutation_rate = 0.2;
    std::string initialization = "random";
    std::string decoder = "append";
    std::string encoding = "fifo";
    int mutation_swaps = 1;
    double mutation_span = 1.0;
    int plateau_steps = 0;
    int candidate_limit = 0; // zero: exact evaluation of the complete neighborhood
    std::string mutation_operator = "chromosome";
    std::string local_search_mode = "descent";
    double ls_temperature = 0.25; // initial annealing temperature / mean processing time
    double ls_final_temperature_ratio = 0.1;
};

struct LocalSearchStats {
    long long passes = 0;
    long long candidates = 0;
    long long accepted = 0;
    long long rejected = 0;
    long long neutral = 0;
    long long uphill = 0;
};

// A neighborhood proposes insertion moves; the scaffold owns acceptance.
using NeighborhoodFunction = void (*)(const Solution&, const std::vector<Block>&,
                                      std::vector<Move>&);
static thread_local std::vector<Move>* collected_neighbors = nullptr;

bool valid_insertion(const Solution& sol, const Move& move) {
    const auto& inst = *sol.instance;
    return move.machine >= 1 && move.machine <= inst.M &&
        move.u >= 1 && move.u <= inst.total_operations &&
        move.v >= 1 && move.v <= inst.total_operations &&
        inst.op_machine_id[move.u] == move.machine &&
        inst.op_machine_id[move.v] == move.machine &&
        sol.op_pos_on_mach[move.u] < sol.op_pos_on_mach[move.v];
}

struct SolveResult {
    Solution best_solution;
    int best_makespan = 0;
    double best_cpu_seconds = 0.0;
    int best_iteration = 0;
    double total_cpu_seconds = 0.0;
    int total_iterations = 0;
    std::string scaffold = "ts";
    GAConfig ga_config;
    LocalSearchStats local_search;
    long long decoded_solutions = 0;
    long long mutation_moves = 0;
};


// hash tabu
struct HashMatrix {
    int stride = 0;
    std::vector<int> data;

    void reset(int operations) {
        stride = operations + 1;
        data.assign(stride * stride, 0);
    }

    int* operator[](int row) { return data.data() + row * stride; }
    const int* operator[](int row) const { return data.data() + row * stride; }
};

struct SearchState {
    bool tabu_enabled = true;
    HashMatrix edge_hash1;
    HashMatrix edge_hash2;
    HashMatrix edge_hash3;
    std::vector<unsigned char> tabu_list1;
    std::vector<unsigned char> tabu_list2;
    std::vector<unsigned char> tabu_list3;
    int sol_hash1 = 0;
    int sol_hash2 = 0;
    int sol_hash3 = 0;

    explicit SearchState(int operations = 0, bool enable_tabu = true)
        : tabu_enabled(enable_tabu) { reset(operations); }

    void reset(int operations) {
        if (!tabu_enabled) {
            sol_hash1 = sol_hash2 = sol_hash3 = 0;
            return;
        }
        edge_hash1.reset(operations);
        edge_hash2.reset(operations);
        edge_hash3.reset(operations);
        tabu_list1.assign(HASH_LEN, 0);
        tabu_list2.assign(HASH_LEN, 0);
        tabu_list3.assign(HASH_LEN, 0);
        sol_hash1 = sol_hash2 = sol_hash3 = 0;
    }

    void clear_tabu() {
        std::fill(tabu_list1.begin(), tabu_list1.end(), 0);
        std::fill(tabu_list2.begin(), tabu_list2.end(), 0);
        std::fill(tabu_list3.begin(), tabu_list3.end(), 0);
    }
};

SearchState* search_state = nullptr;

SearchState& active_state() {
    if (search_state == nullptr) {
        throw std::runtime_error("SearchState is not initialized");
    }
    return *search_state;
}


std::mt19937 rng_engine;
inline int random_int(int n) {
    std::uniform_int_distribution<int> dis(1, n);
	return dis(rng_engine);
}

double process_cpu_seconds() {
#ifdef _WIN32
    FILETIME creation_time, exit_time, kernel_time, user_time;
    if (!GetProcessTimes(
            GetCurrentProcess(), &creation_time, &exit_time, &kernel_time, &user_time)) {
        throw std::runtime_error("GetProcessTimes failed");
    }
    ULARGE_INTEGER kernel_ticks;
    kernel_ticks.LowPart = kernel_time.dwLowDateTime;
    kernel_ticks.HighPart = kernel_time.dwHighDateTime;
    ULARGE_INTEGER user_ticks;
    user_ticks.LowPart = user_time.dwLowDateTime;
    user_ticks.HighPart = user_time.dwHighDateTime;
    return static_cast<double>(kernel_ticks.QuadPart + user_ticks.QuadPart) / 10000000.0;
#else
    return static_cast<double>(std::clock()) / CLOCKS_PER_SEC;
#endif
}


void read_json_instance(Instance& inst, const std::string& input_path);
void random_initialize(Solution& sol);
std::vector<Block> calculate_blocks(const Solution& sol);
void calculate_q_value(Solution& sol);
std::tuple<int, int, int> calculate_hash_value(const Solution& sol, const Move& move, const SearchState& state);
bool is_tabu(const Solution& sol, const Move& move, SearchState& state);
bool is_feasible(const Solution& sol, const Move& move);
void apply_move(Solution& sol, const Move& move, SearchState& state);
void random_move(Solution& sol, SearchState& state, int JumpLen);
void tabu_search(Solution& sol, const std::vector<Block>& blocks, SearchState& state);
SolveResult solve(const Instance& inst, Solution& sol, SearchState& state, double time_limit, int lower_bound);
void write_json_solution(
    const SolveResult& result,
    const std::string& output_path,
    unsigned seed,
    double wall_seconds
);


// Read the repository's normalized JSP schema directly. The relevant fields
// are jobs, machines, and a flat data array of objects containing job,
// operation, machine, and duration. All indices are zero-based in JSON.
void read_json_instance(Instance& inst, const std::string& input_path) {
    std::ifstream input(input_path);
    if (!input.is_open()) {
        throw std::runtime_error("cannot open JSON instance: " + input_path);
    }
    std::string text(
        (std::istreambuf_iterator<char>(input)),
        std::istreambuf_iterator<char>()
    );
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) {
        throw std::runtime_error("empty instance input");
    }
    if (text[first] != '{') {
        // AutoND benchmarks use a dimensions line followed by zero-based
        // machine/duration pairs. Normalize them into the same JSON schema.
        std::istringstream lines(text);
        std::string line;
        std::ostringstream values;
        while (std::getline(lines, line)) {
            const auto content = line.find_first_not_of(" \t\r");
            if (content == std::string::npos || line[content] == '#') continue;
            values << line << '\n';
        }
        std::istringstream rows(values.str());
        if (!std::getline(rows, line)) throw std::runtime_error("missing dimensions");
        std::istringstream dimensions(line);
        int jobs = 0, machines = 0;
        if (!(dimensions >> jobs >> machines) || jobs <= 0 || machines <= 0
            || jobs > std::numeric_limits<int>::max() / machines) {
            throw std::runtime_error("invalid benchmark dimensions");
        }
        std::ostringstream normalized;
        normalized << "{\"jobs\":" << jobs << ",\"machines\":" << machines
                   << ",\"data\":[";
        for (int job = 0; job < jobs; ++job) {
            std::vector<bool> seen_machine(machines, false);
            for (int operation = 0; operation < machines; ++operation) {
                int machine = -1, duration = 0;
                if (!(rows >> machine >> duration) || machine < 0 || machine >= machines
                    || duration <= 0 || seen_machine[machine]) {
                    throw std::runtime_error("invalid benchmark machine/duration pair");
                }
                seen_machine[machine] = true;
                if (job || operation) normalized << ',';
                normalized << "{\"job\":" << job << ",\"operation\":" << operation
                           << ",\"machine\":" << machine << ",\"duration\":" << duration << '}';
            }
        }
        std::string extra;
        if (rows >> extra) throw std::runtime_error("extra benchmark operation data");
        normalized << "]}";
        text = normalized.str();
    }

    auto integer_field = [](const std::string& object, const std::string& name) {
        const std::string key = "\"" + name + "\"";
        const size_t key_pos = object.find(key);
        if (key_pos == std::string::npos) {
            throw std::runtime_error("missing JSON integer field: " + name);
        }
        const size_t colon = object.find(':', key_pos + key.size());
        if (colon == std::string::npos) {
            throw std::runtime_error("malformed JSON field: " + name);
        }
        size_t number = colon + 1;
        while (number < object.size() && std::isspace(
            static_cast<unsigned char>(object[number])
        )) {
            ++number;
        }
        char* end = nullptr;
        const long long value = std::strtoll(object.c_str() + number, &end, 10);
        if (end == object.c_str() + number) {
            throw std::runtime_error("invalid JSON integer field: " + name);
        }
        return value;
    };

    const long long jobs = integer_field(text, "jobs");
    const long long machines = integer_field(text, "machines");
    if (jobs <= 0 || machines <= 0 || jobs > std::numeric_limits<int>::max()
        || machines > std::numeric_limits<int>::max()) {
        throw std::runtime_error("JSON instance requires valid positive dimensions");
    }
    inst.N = static_cast<int>(jobs);
    inst.M = static_cast<int>(machines);

    inst.total_operations = inst.N * inst.M;
    inst.op_machine_id.assign(inst.total_operations + 1, 0);
    inst.op_proc_time.assign(inst.total_operations + 1, 0);
    inst.job_predecessor.assign(inst.total_operations + 1, 0);
    inst.job_successor.assign(inst.total_operations + 1, 0);
    std::vector<unsigned char> seen(inst.total_operations, 0);
    const size_t data_key = text.find("\"data\"");
    size_t cursor = data_key == std::string::npos
        ? std::string::npos
        : text.find('[', data_key + 6);
    if (cursor == std::string::npos) {
        throw std::runtime_error("normalized JSON instance is missing data array");
    }
    ++cursor;
    int records = 0;
    while (cursor < text.size()) {
        cursor = text.find_first_not_of(" \t\r\n,", cursor);
        if (cursor == std::string::npos) break;
        if (text[cursor] == ']') {
            ++cursor;
            break;
        }
        if (text[cursor] != '{') {
            throw std::runtime_error("data array must contain JSON objects");
        }
        const size_t object_end = text.find('}', cursor + 1);
        if (object_end == std::string::npos) {
            throw std::runtime_error("unterminated operation object in data array");
        }
        const std::string object = text.substr(cursor, object_end - cursor + 1);
        const long long job = integer_field(object, "job");
        const long long operation = integer_field(object, "operation");
        const long long machine = integer_field(object, "machine");
        const long long duration = integer_field(object, "duration");
        if (job < 0 || job >= inst.N || operation < 0 || operation >= inst.M
            || machine < 0 || machine >= inst.M || duration <= 0
            || duration > std::numeric_limits<int>::max()) {
            throw std::runtime_error("invalid operation record in normalized JSON");
        }
        const int flat = static_cast<int>(job) * inst.M
            + static_cast<int>(operation);
        if (seen[flat]) {
            throw std::runtime_error("duplicate job/operation record in normalized JSON");
        }
        seen[flat] = 1;
        const int op = flat + 1;
        inst.op_machine_id[op] = static_cast<int>(machine) + 1;
        inst.op_proc_time[op] = static_cast<int>(duration);
        ++records;
        cursor = object_end + 1;
    }
    if (records != inst.total_operations) {
        throw std::runtime_error(
            "normalized JSON data count does not match jobs * machines"
        );
    }

    for (int op = 1; op <= inst.total_operations; ++op) {
		if ((op - 1) % inst.M == 0)
			inst.job_predecessor[op] = 0;
		else
			inst.job_predecessor[op] = op - 1;

		if (op % inst.M == 0)
			inst.job_successor[op] = 0;
		else
			inst.job_successor[op] = op + 1;
	}
}

// randomly generate an initial solution
void random_initialize(Solution& sol) {
    const Instance& inst = *sol.instance;
	int N = inst.N;
	int M = inst.M;
    int O = inst.total_operations;
    sol.reset(&inst);
    active_state().reset(O);
    std::vector<int> job_line(N + 1, 0);
    std::vector<int> machine_line(M + 1, 0);
	int temp_m, temp_j, temp_op, op_pos_on_mach;
    int jp, mp, js, ms;

    for (int placed = 1; placed <= O; placed++) {
        temp_j = random_int(N);
        while (job_line[temp_j] >= M) {
            temp_j = temp_j % N + 1;
        }
        int op_idx_in_job = ++job_line[temp_j];
        temp_op = (temp_j - 1) * M + op_idx_in_job;

        temp_m = inst.op_machine_id[temp_op];
		op_pos_on_mach = ++machine_line[temp_m];
        sol.machine_sequence[temp_m][op_pos_on_mach] = temp_op;
        sol.op_pos_on_mach[temp_op] = op_pos_on_mach;
        const int previous = sol.machine_sequence[temp_m][op_pos_on_mach - 1];
        sol.machine_predecessor[temp_op] = previous;
        if (previous != 0) sol.machine_successor[previous] = temp_op;
    }

    // compute makespan
	// pred_ready_flag[][]: +1:machine predecessor is ready; +1:job predecessor is ready
    std::vector<int> pred_ready_flag(O + 1, 0);
	std::queue<int> op_queue;

    for (int m = 1; m <= M; m++) {
        pred_ready_flag[sol.machine_sequence[m][1]] = 1;
	}
    for (int pos = 1; pos <= N; pos++) {
		temp_op = (pos - 1) * M + 1;
        pred_ready_flag[temp_op]++;
        if (pred_ready_flag[temp_op] == 2)
            op_queue.push(temp_op);
    }

    while (!op_queue.empty()) {
        temp_op = op_queue.front();
		op_queue.pop();
        jp = sol.getJobPred(temp_op);
        mp = sol.getMachPred(temp_op);
		sol.op_start_time[temp_op] = std::max(sol.getEndTime(mp), sol.getEndTime(jp));

        js = sol.getJobSucc(temp_op);
        ms = sol.getMachSucc(temp_op);
        if (js != 0) {
            pred_ready_flag[js]++;
            if (pred_ready_flag[js] == 2)
                op_queue.push(js);
        }
        if (ms != 0) {
            pred_ready_flag[ms]++;
            if (pred_ready_flag[ms] == 2)
                op_queue.push(ms);
        }
    }

	// compute makespan
	sol.makespan_tail_ops.clear();
	int max_makespan = 0;
    for (int m = 1; m <= M; m++) {
		int last_op_id = sol.machine_sequence[m][N];
		int current_end_time = sol.getEndTime(last_op_id);
        if (current_end_time > max_makespan) {
            max_makespan = current_end_time;
            sol.makespan_tail_ops.clear();
            sol.makespan_tail_ops.push_back(last_op_id);
        } else if (current_end_time == max_makespan) {
            sol.makespan_tail_ops.push_back(last_op_id);
        }
	}
    sol.makespan = max_makespan;

    // initialize hash: assign random values to each edge
    SearchState& st = active_state();
    if (!st.tabu_enabled) return;
    st.clear_tabu();

    int temp_op1, temp_op2;
    st.sol_hash1 = st.sol_hash2 = st.sol_hash3 = 0;
    for (int m = 1; m <= M; m++) {
        for (int pos1 = 1; pos1 < N; pos1++) {
            temp_op1 = sol.machine_sequence[m][pos1];
            for (int pos2 = pos1 + 1; pos2 <= N; pos2++) {
                temp_op2 = sol.machine_sequence[m][pos2];
                st.edge_hash1[temp_op1][temp_op2] = random_int(100000);
                st.edge_hash1[temp_op2][temp_op1] = random_int(100000);
                st.edge_hash2[temp_op1][temp_op2] = random_int(100000);
                st.edge_hash2[temp_op2][temp_op1] = random_int(100000);
                st.edge_hash3[temp_op1][temp_op2] = random_int(100000);
                st.edge_hash3[temp_op2][temp_op1] = random_int(100000);
                if (pos2 == pos1 + 1) { // record the hash value of the current solution
                    st.sol_hash1 = (st.sol_hash1 + st.edge_hash1[temp_op1][temp_op2]) % HASH_LEN;
                    st.sol_hash2 = (st.sol_hash2 + st.edge_hash2[temp_op1][temp_op2]) % HASH_LEN;
                    st.sol_hash3 = (st.sol_hash3 + st.edge_hash3[temp_op1][temp_op2]) % HASH_LEN;
                }
            }
        }
    }

    st.tabu_list1[st.sol_hash1] = 1;
    st.tabu_list2[st.sol_hash2] = 1;
    st.tabu_list3[st.sol_hash3] = 1;
}

// find the critical path and blocks
std::vector<Block> calculate_blocks(const Solution& sol) {
	const Instance& inst = *sol.instance;
	int N = sol.instance -> N;
	int M = sol.instance -> M;
	static thread_local std::vector<int> op_queue;
    op_queue.clear();
    std::size_t queue_head = 0;
    static thread_local std::vector<char> critical;
    critical.assign(inst.total_operations + 1, 0);

	for (int op : sol.makespan_tail_ops) {
		op_queue.push_back(op);
	}

    // use a queue to do BFS and build the critical path in critical_path[][]
    while (queue_head < op_queue.size()) {
        int temp_op = op_queue[queue_head++];
        int mp = sol.getMachPred(temp_op);
        int jp = sol.getJobPred(temp_op);
        if (critical[temp_op] == 0) {
            critical[temp_op] = 1;
            if (mp != 0 && sol.op_start_time[temp_op] == sol.getEndTime(mp))
                op_queue.push_back(mp);
            if (jp != 0 && sol.op_start_time[temp_op] == sol.getEndTime(jp))
                op_queue.push_back(jp);
        }
    }

    std::vector<Block> blocks;
    blocks.reserve(M);
    for (int m = 1; m <= M; ++m) {
        for (int pos = 1; pos <= N; ++pos) {
            if (critical[sol.machine_sequence[m][pos]] == 1) {
                int start_pos = pos;
                ++pos;
                while (pos <= N && critical[sol.machine_sequence[m][pos]] == 1
                       && sol.op_start_time[sol.machine_sequence[m][pos]]
                          == sol.getEndTime(sol.machine_sequence[m][pos - 1])) {
                    ++pos;
                }
                int end_pos = pos - 1;
                blocks.push_back({m, start_pos, end_pos});
                // The next position may be critical on another path after
                // an idle gap; let the outer loop inspect it as well.
                --pos;
            }
        }
    }

    return blocks;
}

// compute Q value (remaining time from this operation to the end)
void calculate_q_value(Solution& sol) {
	int N = sol.instance -> N;
	int M = sol.instance -> M;

    int operation;
	static thread_local std::vector<int> op_queue;
    op_queue.clear();
    std::size_t queue_head = 0;
	static thread_local std::vector<int> succ_ready_flag;
    succ_ready_flag.assign(N * M + 1, 0);
    succ_ready_flag[0] = 1;

    for (int m = 1; m <= M; ++m)
        succ_ready_flag[sol.machine_sequence[m][N]]++;
    for (int j = 1; j <= N; ++j) {
        succ_ready_flag[j * M]++;
        if (succ_ready_flag[j * M] == 2)
            op_queue.push_back(j * M);
    }

    while (queue_head < op_queue.size()) {
        operation = op_queue[queue_head++];

        int js  = sol.getJobSucc(operation);
        int ms = sol.getMachSucc(operation);
		int jp = sol.getJobPred(operation);
		int mp = sol.getMachPred(operation);
        sol.op_q_value[operation] = std::max(sol.op_q_value[js], sol.op_q_value[ms]) + sol.instance->op_proc_time[operation];

        if (mp != 0) {
            succ_ready_flag[mp]++;
            if (succ_ready_flag[mp] == 2)
                op_queue.push_back(mp);
        }
        if (jp != 0) {
            succ_ready_flag[jp]++;
            if (succ_ready_flag[jp] == 2)
                op_queue.push_back(jp);
        }
    }
}

// compute Hash value
std::tuple<int, int, int> calculate_hash_value(const Solution& sol, const Move& move, const SearchState& state) {
    if (!state.tabu_enabled) return {0, 0, 0};
    int u = move.u;
    int v = move.v;
	int MP_u = sol.getMachPred(u);
    int MS_u = sol.getMachSucc(u);
    int MP_v = sol.getMachPred(v);
    int MS_v = sol.getMachSucc(v);
    long long h1, h2, h3;

    if (!move.backward) {   // put u after v (Forward Move)
        h1 = (long long)state.sol_hash1 + state.edge_hash1[MP_u][MS_u] + state.edge_hash1[v][u] + state.edge_hash1[u][MS_v]
                                  - state.edge_hash1[MP_u][u] - state.edge_hash1[u][MS_u] - state.edge_hash1[v][MS_v];
        
        h2 = (long long)state.sol_hash2 + state.edge_hash2[MP_u][MS_u] + state.edge_hash2[v][u] + state.edge_hash2[u][MS_v]
                                  - state.edge_hash2[MP_u][u] - state.edge_hash2[u][MS_u] - state.edge_hash2[v][MS_v];
        
        h3 = (long long)state.sol_hash3 + state.edge_hash3[MP_u][MS_u] + state.edge_hash3[v][u] + state.edge_hash3[u][MS_v]
                                  - state.edge_hash3[MP_u][u] - state.edge_hash3[u][MS_u] - state.edge_hash3[v][MS_v];
    } else {                // put v before u (Backward Move)
        h1 = (long long)state.sol_hash1 + state.edge_hash1[MP_u][v] + state.edge_hash1[v][u] + state.edge_hash1[MP_v][MS_v]
                                  - state.edge_hash1[MP_u][u] - state.edge_hash1[MP_v][v] - state.edge_hash1[v][MS_v];
        
        h2 = (long long)state.sol_hash2 + state.edge_hash2[MP_u][v] + state.edge_hash2[v][u] + state.edge_hash2[MP_v][MS_v]
                                  - state.edge_hash2[MP_u][u] - state.edge_hash2[MP_v][v] - state.edge_hash2[v][MS_v];
        
        h3 = (long long)state.sol_hash3 + state.edge_hash3[MP_u][v] + state.edge_hash3[v][u] + state.edge_hash3[MP_v][MS_v]
                                  - state.edge_hash3[MP_u][u] - state.edge_hash3[MP_v][v] - state.edge_hash3[v][MS_v];
    }

    // Normalize negative modulo results: (a % n + n) % n.
    int res_h1 = (h1 % HASH_LEN + HASH_LEN) % HASH_LEN;
    int res_h2 = (h2 % HASH_LEN + HASH_LEN) % HASH_LEN;
    int res_h3 = (h3 % HASH_LEN + HASH_LEN) % HASH_LEN;

    return {res_h1, res_h2, res_h3};
}

// return true if the solution after move is tabu, false otherwise
bool is_tabu(const Solution& sol, const Move& move, SearchState& state) {
    if (!state.tabu_enabled) return false;
	auto [temp_h1, temp_h2, temp_h3] = calculate_hash_value(sol, move, state);

    if (state.tabu_list1[temp_h1] && state.tabu_list2[temp_h2] && state.tabu_list3[temp_h3]) {
        return true;
    } else {
        state.tabu_list1[temp_h1] = state.tabu_list2[temp_h2] = state.tabu_list3[temp_h3] = 1; // mark evaluated solution
        return false; // not tabu
    }
}

// return true if the solution after move is feasible, false otherwise
bool is_feasible(const Solution& sol, const Move& move) {
	int u = move.u;
	int v = move.v;
    if (u <= 0 || v <= 0) return false;
	if (!move.backward) {	// put u after v
		return sol.op_q_value[v] >= sol.op_q_value[sol.getJobSucc(u)];
	} else {				// put v before u
		return sol.getEndTime(u) >= sol.getEndTime(sol.getJobPred(v));
	}
}

// apply a move and update data structures
void apply_move(Solution& sol, const Move& move, SearchState& state) {
    if (collected_neighbors != nullptr) {
        if (valid_insertion(sol, move)) collected_neighbors->push_back(move);
        return;
    }
	const Instance& inst = *sol.instance;
	int N = sol.instance -> N;
	int M = sol.instance -> M;
    // everything else is a trial; this function actually applies the selected move
    int machine = move.machine;
    int u = move.u;
    int v = move.v;
	int u_pos_on_mach = sol.op_pos_on_mach[u];
    int v_pos_on_mach = sol.op_pos_on_mach[v];
    int temp_op, temp_m, jp, mp, js, ms;
    if (state.tabu_enabled) {
        std::tie(state.sol_hash1, state.sol_hash2, state.sol_hash3) = calculate_hash_value(sol, move, state);
        state.tabu_list1[state.sol_hash1] = state.tabu_list2[state.sol_hash2] = state.tabu_list3[state.sol_hash3] = 1;
    }

	// after selecting the neighborhood, update sol_hash, machine_sequence and op_pos_on_mach
    if (move.backward) {        // backward move
        temp_op = v;
        for (int w = v_pos_on_mach; w >= u_pos_on_mach; w--) {
            if (w == u_pos_on_mach) {
                sol.machine_sequence[machine][w] = temp_op;
				sol.op_pos_on_mach[temp_op] = u_pos_on_mach;
            } else {
                sol.machine_sequence[machine][w] = sol.machine_sequence[machine][w - 1];
				sol.op_pos_on_mach[sol.machine_sequence[machine][w]] = w;
			}
        }
    } else { // forward move
        temp_op = u;
        for (int w = u_pos_on_mach; w <= v_pos_on_mach; w++) {
            if (w == v_pos_on_mach) {
                sol.machine_sequence[machine][w] = temp_op;
				sol.op_pos_on_mach[temp_op] = v_pos_on_mach;
            } else {
                sol.machine_sequence[machine][w] = sol.machine_sequence[machine][w + 1];
				sol.op_pos_on_mach[sol.machine_sequence[machine][w]] = w;
            }
        }
    }

    sol.refresh_machine_adjacency(machine, u_pos_on_mach, v_pos_on_mach);

	// for each machine, from which operation position must be updated after applying a move.
    static thread_local std::vector<int> update_start_pos;
    static thread_local std::vector<int> update_mark_of_op;
    update_start_pos.assign(M + 1, N + 1);
    update_mark_of_op.assign(inst.total_operations + 1, 0);
    update_start_pos[machine] = u_pos_on_mach;

	// update_mark_of_op[i] = 1 indicates that operation i is affected by the move, need to be updated.
	static thread_local std::vector<int> op_queue;
    op_queue.clear();
    std::size_t queue_head = 0;
    op_queue.push_back(sol.machine_sequence[machine][u_pos_on_mach]);
    update_mark_of_op[0] = 1;

    while (queue_head < op_queue.size()) {
        temp_op = op_queue[queue_head++];
        js = sol.getJobSucc(temp_op);
        ms = sol.getMachSucc(temp_op);
        temp_m = inst.op_machine_id[temp_op];

        update_start_pos[temp_m] = std::min(update_start_pos[temp_m], sol.op_pos_on_mach[temp_op]);

        if (update_mark_of_op[js] != 1) {
            update_mark_of_op[js] = 1;
            op_queue.push_back(js);
        }
        if (update_mark_of_op[ms] != 1) {
            update_mark_of_op[ms] = 1;
            op_queue.push_back(ms);
        }
    }

    // pred_ready_flag[][]: +1:machine predecessor is ready; +1:job predecessor is ready
	static thread_local std::vector<int> pred_ready_flag;
    if ((int)pred_ready_flag.size() < inst.total_operations + 1) {
        pred_ready_flag.resize(inst.total_operations + 1);
    }
    for (int m = 1; m <= M; m++) {
        for (int pos = update_start_pos[m]; pos <= N; pos++) {
			temp_op = sol.machine_sequence[m][pos];
            pred_ready_flag[temp_op] = 0;
            jp = sol.getJobPred(temp_op);
            mp = sol.getMachPred(temp_op);
            if (mp == 0 || sol.op_pos_on_mach[mp] < update_start_pos[inst.op_machine_id[mp]]) // mp does not need to be updated
                pred_ready_flag[temp_op]++;
            if (jp == 0 || sol.op_pos_on_mach[jp] < update_start_pos[inst.op_machine_id[jp]]) // jp does not need to be updated
                pred_ready_flag[temp_op]++;
        }
	}

	// update start time (depends on mach_pred and job_pred)
    op_queue.clear();
    queue_head = 0;
    op_queue.push_back(sol.machine_sequence[machine][u_pos_on_mach]);
    while (queue_head < op_queue.size()) {
        temp_op = op_queue[queue_head++];
        jp = sol.getJobPred(temp_op);
        mp = sol.getMachPred(temp_op);
		sol.op_start_time[temp_op] = std::max(sol.getEndTime(mp), sol.getEndTime(jp));

        js = sol.getJobSucc(temp_op);
        ms = sol.getMachSucc(temp_op);
        if (js != 0) {
            pred_ready_flag[js]++;
            if (pred_ready_flag[js] == 2)
                op_queue.push_back(js);
        }
        if (ms != 0) {
            pred_ready_flag[ms]++;
            if (pred_ready_flag[ms] == 2)
                op_queue.push_back(ms);
        }
    }

    // recompute makespan
    sol.makespan_tail_ops.clear();
    int max_makespan = 0; 
    for (int m = 1; m <= M; m++) {
        int last_op_id = sol.machine_sequence[m][N];
        int current_end_time = sol.getEndTime(last_op_id);
        if (current_end_time > max_makespan) {
            max_makespan = current_end_time;
            sol.makespan_tail_ops.clear();
            sol.makespan_tail_ops.push_back(last_op_id);
        } else if (current_end_time == max_makespan) {
            sol.makespan_tail_ops.push_back(last_op_id);
        }
    }
    
    sol.makespan = max_makespan; // makespan of the current solution
}

// perturb
void random_move(Solution& sol, SearchState& state, int JumpLen){
    if (collected_neighbors != nullptr) return; // fallback is not part of the neighborhood
    int u_idx, v_idx;

    // experiments show that moving the critical block is better in all cases
    for (int i=1; i <= JumpLen; i++) {
        std::vector<Move> feasible_moves;
        auto blocks = calculate_blocks(sol);
        calculate_q_value(sol);

        for (const auto& block : blocks) {
            if (block.length() == 1) continue;
            int machine = block.machine;
            int end_pos = block.end_pos;   // index on the machine of the ending node
            int start_pos = block.start_pos;   // index on the machine of the starting node

            // all feasible moves involving the block head u
            for (int v_relative_pos = 2; v_relative_pos <= block.length(); v_relative_pos++) {
                u_idx = sol.machine_sequence[machine][start_pos];   					// global index of u
                v_idx = sol.machine_sequence[machine][start_pos + v_relative_pos - 1];	// global index of v
                if (sol.op_q_value[v_idx] >= sol.op_q_value[sol.getJobSucc(u_idx)]) {
                    feasible_moves.push_back({machine, u_idx, v_idx, 0});
                }
                if (sol.getEndTime(u_idx) >= sol.getEndTime(sol.getJobPred(v_idx))) {
                    feasible_moves.push_back({machine, u_idx, v_idx, 1});
                }
            }

            // all feasible moves involving the block tail v
            for (int u_relative_pos = 1; u_relative_pos <= block.length() - 1; u_relative_pos++) {
                u_idx = sol.machine_sequence[machine][start_pos + u_relative_pos - 1];	// global index of u
                v_idx = sol.machine_sequence[machine][end_pos];   						// global index of v
                if (sol.op_q_value[v_idx] >= sol.op_q_value[sol.getJobSucc(u_idx)]) {
                    feasible_moves.push_back({machine, u_idx, v_idx, 0});
                }
                if (sol.getEndTime(u_idx) >= sol.getEndTime(sol.getJobPred(v_idx))) {
                    feasible_moves.push_back({machine, u_idx, v_idx, 1});
                }
            }
        }

        if (feasible_moves.empty()) {
            cout << "no available neighboring solution" << endl;
        } else {
            int idx = random_int(feasible_moves.size()) - 1; 
            Move move = feasible_moves[idx];
            apply_move(sol, move, state);
        }
    }
}

// estimate the makespan after move, and update candidate moves
int Estimate_Move(const Solution& sol, const Move& mv) {
    if (collected_neighbors != nullptr) {
        if (!valid_insertion(sol, mv)) return std::numeric_limits<int>::max();
        collected_neighbors->push_back(mv);
    }
	int N = sol.instance -> N;
	static thread_local std::vector<int> est_head_time;
    static thread_local std::vector<int> est_tail_time;
    est_head_time.resize(N + 2);
    est_tail_time.resize(N + 2);
	int temp_mk = 0;

	const Instance& inst = *sol.instance;
	int m = mv.machine;
    int u = mv.u;
    int v = mv.v;

	if (!mv.backward) {
        // put u after v
        int first_pos = sol.op_pos_on_mach[u] + 1;
    	int last_pos  = sol.op_pos_on_mach[v] + 1;
		int len = last_pos - first_pos + 1;

		// 1. forward R
        for (int k = 1; k <= len; ++k) {
            int w = k == len ? u : sol.machine_sequence[m][first_pos + k - 1];
            if (k == 1) {
                if (sol.getMachPred(u) == 0)
                    est_head_time[k] = sol.getEndTime(sol.getJobPred(w));
                else
                    est_head_time[k] = std::max(sol.getEndTime(sol.getJobPred(w)),
                                           		sol.getEndTime(sol.getMachPred(u)));
            } else if (k == len) {
                est_head_time[k] = std::max(sol.getEndTime(sol.getJobPred(u)),
                                       		est_head_time[k - 1] + inst.op_proc_time[v]);
            } else {
                est_head_time[k] = std::max(sol.getEndTime(sol.getJobPred(w)),
                                       		est_head_time[k - 1] + inst.op_proc_time[sol.getMachPred(w)]);
            }
        }

        // 2. backward Q
        for (int k = len; k >= 1; --k) {
            int w = k == len ? u : sol.machine_sequence[m][first_pos + k - 1];
            if (k == len) {
                if (sol.getMachSucc(v) == 0)
                    est_tail_time[k] = inst.op_proc_time[u] + sol.op_q_value[sol.getJobSucc(u)];
                else
                    est_tail_time[k] = inst.op_proc_time[u] +
                        std::max(sol.op_q_value[sol.getJobSucc(u)], sol.op_q_value[sol.getMachSucc(v)]);
            } else if (k == len - 1) {
                est_tail_time[k] = inst.op_proc_time[v] +
                    std::max(sol.op_q_value[sol.getJobSucc(v)], est_tail_time[k + 1]);
            } else {					//
                est_tail_time[k] = inst.op_proc_time[w] +
                    std::max(sol.op_q_value[sol.getJobSucc(w)], est_tail_time[k + 1]);
            }
			
			// update temp_makespan
            if (est_head_time[k] + est_tail_time[k] > temp_mk)
                temp_mk = est_head_time[k] + est_tail_time[k];
        }
        
		return temp_mk;
    } else {
        // put v before u
		int first_pos = sol.op_pos_on_mach[u] - 1;
    	int last_pos  = sol.op_pos_on_mach[v] - 1;
		int len = last_pos - first_pos + 1;

        // 1. forward R
        for (int k = 1; k <= len; ++k) {
            int w = sol.machine_sequence[m][first_pos + k - 1];
            if (k == 1) {
                if (sol.getMachPred(u) == 0)
                    est_head_time[k] = sol.getEndTime(sol.getJobPred(v));
                else
                    est_head_time[k] = std::max(sol.getEndTime(sol.getJobPred(v)),
                                           sol.getEndTime(sol.getMachPred(u)));
            } else if (k == 2) {
                est_head_time[k] = std::max(sol.getEndTime(sol.getJobPred(u)),
                                       est_head_time[k - 1] + inst.op_proc_time[v]);
            } else {
                est_head_time[k] = std::max(sol.getEndTime(sol.getJobPred(w)),
                                       est_head_time[k - 1] + inst.op_proc_time[sol.getMachPred(w)]);
            }
        }

        // 2. backward
        for (int k = len; k >= 1; --k) {
            int w = sol.machine_sequence[m][first_pos + k - 1];
            if (k == len) {
                if (sol.getMachSucc(v) == 0)
                    est_tail_time[k] = inst.op_proc_time[w] + sol.op_q_value[sol.getJobSucc(w)];
                else
                    est_tail_time[k] = inst.op_proc_time[w] +
                        std::max(sol.op_q_value[sol.getJobSucc(w)], sol.op_q_value[sol.getMachSucc(v)]);
            } else if (k == 1) {
                est_tail_time[k] = inst.op_proc_time[v] +
                    std::max(sol.op_q_value[sol.getJobSucc(v)], est_tail_time[k + 1]);
            } else {
                est_tail_time[k] = inst.op_proc_time[w] +
                    std::max(sol.op_q_value[sol.getJobSucc(w)], est_tail_time[k + 1]);
            }

			// update temp_makespan
            if (est_head_time[k] + est_tail_time[k] > temp_mk)
                temp_mk = est_head_time[k] + est_tail_time[k];
        }
        
		return temp_mk;
    };
};


bool is_tabu(const Solution& sol, const Move& move) {
    return is_tabu(sol, move, active_state());
}
void apply_move(Solution& sol, const Move& move) {
    apply_move(sol, move, active_state());
}
void random_move(Solution& sol, int steps) {
    random_move(sol, active_state(), steps);
}

void generate_neighbors(const Solution& sol, const std::vector<Block>& blocks,
                        std::vector<Move>& moves);

// ===== BEGIN LLM EDIT REGION =====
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

// ===== END LLM EDIT REGION =====

using LegacyNeighborhoodFunction = void (*)(Solution&, const std::vector<Block>&, SearchState&);

// Compatibility adapter: collect all scored/proposed moves on a copy, with
// tabu disabled and random fallback suppressed. Legacy ranking/pruning still
// affects enumeration; greedy acceptance belongs exclusively to the scaffold.
void collect_legacy_neighbors(const Solution& sol, const std::vector<Block>& blocks,
                             std::vector<Move>& moves, LegacyNeighborhoodFunction legacy) {
    moves.clear();
    Solution scratch = sol;
    SearchState state(sol.instance->total_operations, false);
    struct Guard {
        SearchState* previous_state = search_state;
        std::vector<Move>* previous_collector = collected_neighbors;
        ~Guard() {
            search_state = previous_state;
            collected_neighbors = previous_collector;
        }
    } guard;
    search_state = &state;
    collected_neighbors = &moves;
    legacy(scratch, blocks, state);
    if (scratch.machine_sequence.data != sol.machine_sequence.data ||
        scratch.op_pos_on_mach != sol.op_pos_on_mach ||
        scratch.op_start_time != sol.op_start_time || scratch.makespan != sol.makespan ||
        scratch.machine_predecessor != sol.machine_predecessor ||
        scratch.machine_successor != sol.machine_successor) {
        throw std::runtime_error("Legacy neighborhood modified the schedule directly; use the native interface");
    }
}
#ifndef JSP_NATIVE_NEIGHBORHOOD
void generate_neighbors(const Solution& sol, const std::vector<Block>& blocks,
                        std::vector<Move>& moves) {
    collect_legacy_neighbors(sol, blocks, moves, tabu_search);
}
#else
void tabu_search(Solution&, const std::vector<Block>&, SearchState&) {
    throw std::runtime_error("Native generate_neighbors interface requires the GA scaffold");
}
#endif

// Full graph evaluation is independent of tabu hashes and insertion estimates.
// It validates machine permutations and rejects cycles before accepting a move.
bool recompute_schedule(Solution& sol) {
    const auto& inst = *sol.instance;
    const int O = inst.total_operations;
    std::vector<char> seen(O + 1, false);
    std::fill(sol.op_start_time.begin(), sol.op_start_time.end(), 0);
    std::fill(sol.op_q_value.begin(), sol.op_q_value.end(), 0);
    for (int m = 1; m <= inst.M; ++m) {
        for (int pos = 1; pos <= inst.N; ++pos) {
            const int op = sol.machine_sequence[m][pos];
            if (op < 1 || op > O || seen[op] || inst.op_machine_id[op] != m) return false;
            seen[op] = true;
            sol.op_pos_on_mach[op] = pos;
        }
        sol.refresh_machine_adjacency(m, 1, inst.N);
    }
    std::vector<int> indegree(O + 1);
    std::vector<int> queue;
    queue.reserve(O);
    for (int op = 1; op <= O; ++op) {
        indegree[op] = (sol.getJobPred(op) != 0) + (sol.getMachPred(op) != 0);
        if (indegree[op] == 0) queue.push_back(op);
    }
    for (std::size_t head = 0; head < queue.size(); ++head) {
        const int op = queue[head];
        sol.op_start_time[op] = std::max(sol.getEndTime(sol.getJobPred(op)),
                                        sol.getEndTime(sol.getMachPred(op)));
        // Parallel job/machine edges are counted and decremented separately.
        for (int next : {sol.getJobSucc(op), sol.getMachSucc(op)})
            if (next != 0 && --indegree[next] == 0) queue.push_back(next);
    }
    if (queue.size() != static_cast<std::size_t>(O)) return false;
    sol.makespan = 0;
    sol.makespan_tail_ops.clear();
    for (int m = 1; m <= inst.M; ++m) {
        const int last = sol.machine_sequence[m][inst.N];
        const int end = sol.getEndTime(last);
        if (end > sol.makespan) {
            sol.makespan = end;
            sol.makespan_tail_ops.clear();
        }
        if (end == sol.makespan) sol.makespan_tail_ops.push_back(last);
    }
    return true;
}

bool evaluate_insertion(const Solution& sol, const Move& mv, Solution& trial) {
    if (!valid_insertion(sol, mv)) return false;
    trial = sol;
    const int left = sol.op_pos_on_mach[mv.u];
    const int right = sol.op_pos_on_mach[mv.v];
    int* row = trial.machine_sequence[mv.machine];
    if (mv.backward) {
        std::move_backward(row + left, row + right, row + right + 1);
        row[left] = mv.v;
    } else {
        std::move(row + left + 1, row + right + 1, row + left);
        row[right] = mv.u;
    }
    return recompute_schedule(trial);
}

void canonicalize_neighbors(const Solution& sol, std::vector<Move>& moves) {
    moves.erase(std::remove_if(moves.begin(), moves.end(), [&](const Move& mv) {
        return !valid_insertion(sol, mv);
    }), moves.end());
    for (auto& mv : moves)
        if (sol.op_pos_on_mach[mv.v] == sol.op_pos_on_mach[mv.u] + 1) mv.backward = true;
    const auto key = [](const Move& mv) {
        return std::make_tuple(mv.machine, mv.u, mv.v, mv.backward);
    };
    std::sort(moves.begin(), moves.end(), [&](const Move& a, const Move& b) { return key(a) < key(b); });
    moves.erase(std::unique(moves.begin(), moves.end(), [&](const Move& a, const Move& b) {
        return key(a) == key(b);
    }), moves.end());
}

// GA mutation may worsen an offspring, while elitism preserves the best parent.
// Pick uniformly from feasible proposals, without a tabu table or trajectory.
int mutate_schedule(Solution& sol, NeighborhoodFunction neighborhood, int steps, double deadline) {
    int applied = 0;
    for (int step = 0; step < steps && process_cpu_seconds() < deadline; ++step) {
        calculate_q_value(sol);
        std::vector<Move> moves;
        neighborhood(sol, calculate_blocks(sol), moves);
        canonicalize_neighbors(sol, moves);
        std::shuffle(moves.begin(), moves.end(), rng_engine);
        for (const auto& move : moves) {
            if (process_cpu_seconds() >= deadline) return applied;
            Solution trial;
            if (evaluate_insertion(sol, move, trial)) {
                sol = std::move(trial);
                ++applied;
                break;
            }
        }
        if (moves.empty()) break;
    }
    return applied;
}

int greedy_local_search(Solution& sol, NeighborhoodFunction neighborhood,
                        int max_steps, double cpu_deadline, int lower_bound,
                        LocalSearchStats& stats, int plateau_steps = 0, int candidate_limit = 0) {
    int accepted = 0;
    int neutral_streak = 0;
    for (int step = 0; step < max_steps && sol.makespan > lower_bound; ++step) {
        if (process_cpu_seconds() >= cpu_deadline) break;
        calculate_q_value(sol);
        const auto blocks = calculate_blocks(sol);
        std::vector<Move> moves;
        neighborhood(sol, blocks, moves);
        ++stats.passes;
        // Canonicalize adjacent swaps and deduplicate across overlapping blocks.
        canonicalize_neighbors(sol, moves);
        if (candidate_limit > 0 && moves.size() > static_cast<std::size_t>(candidate_limit)) {
            std::vector<std::pair<int, Move>> ranked;
            for (const auto& mv : moves) ranked.emplace_back(Estimate_Move(sol, mv), mv);
            std::shuffle(ranked.begin(), ranked.end(), rng_engine);
            std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            moves.clear();
            for (int i = 0; i < candidate_limit; ++i) moves.push_back(ranked[i].second);
        }
        Solution best = sol, trial;
        int ties = 0;
        for (const auto& mv : moves) {
            if (process_cpu_seconds() >= cpu_deadline) break;
            ++stats.candidates;
            if (!evaluate_insertion(sol, mv, trial)) {
                ++stats.rejected;
                continue;
            }
            if (trial.makespan < best.makespan) {
                best = trial;
                ties = 1;
            } else if (plateau_steps > 0 && trial.makespan == best.makespan &&
                       random_int(++ties) == 1) best = trial;
        }
        const bool neutral = best.makespan == sol.makespan;
        if (best.makespan > sol.makespan || (neutral &&
            (ties == 0 || neutral_streak >= plateau_steps))) break;
        if (neutral) { ++neutral_streak; ++stats.neutral; }
        else neutral_streak = 0;
        sol = std::move(best);
        ++stats.accepted;
        ++accepted;
    }
    return accepted;
}

// Optional simulated-annealing improvement inside the memetic GA. The walk
// has no history or tabu filtering, and only its best schedule is inherited.
int annealing_local_search(Solution& sol, NeighborhoodFunction neighborhood,
                          int max_steps, double deadline, int lower_bound,
                          LocalSearchStats& stats, double temperature_ratio, int candidate_limit,
                          double final_temperature_ratio = 0.1) {
    Solution current = sol;
    const auto& inst = *sol.instance;
    double mean_duration = 0;
    for (int op = 1; op <= inst.total_operations; ++op) mean_duration += inst.op_proc_time[op];
    mean_duration /= inst.total_operations;
    const double initial_temperature = temperature_ratio * std::max(1.0, mean_duration);
    int accepted = 0;
    for (int step = 0; step < max_steps && sol.makespan > lower_bound &&
                       process_cpu_seconds() < deadline; ++step) {
        calculate_q_value(current);
        std::vector<Move> moves;
        neighborhood(current, calculate_blocks(current), moves);
        ++stats.passes;
        canonicalize_neighbors(current, moves);
        if (moves.empty()) break;
        if (candidate_limit > 0 && moves.size() > static_cast<std::size_t>(candidate_limit)) {
            std::vector<std::pair<int, Move>> ranked;
            for (const auto& mv : moves) ranked.emplace_back(Estimate_Move(current, mv), mv);
            std::shuffle(ranked.begin(), ranked.end(), rng_engine);
            std::stable_sort(ranked.begin(), ranked.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            moves.clear();
            for (int i = 0; i < candidate_limit; ++i) moves.push_back(ranked[i].second);
        }
        std::shuffle(moves.begin(), moves.end(), rng_engine);
        Solution trial;
        bool feasible = false;
        for (const auto& move : moves) {
            if (process_cpu_seconds() >= deadline) break;
            ++stats.candidates;
            if (evaluate_insertion(current, move, trial)) { feasible = true; break; }
            ++stats.rejected;
        }
        if (!feasible) continue;
        const int delta = trial.makespan - current.makespan;
        const double progress = static_cast<double>(step) / std::max(1, max_steps - 1);
        const double temperature = initial_temperature * std::pow(final_temperature_ratio, progress);
        if (delta <= 0 || std::generate_canonical<double, 53>(rng_engine) < std::exp(-delta / temperature)) {
            current = std::move(trial);
            ++stats.accepted;
            ++accepted;
            if (delta == 0) ++stats.neutral;
            if (delta > 0) ++stats.uphill;
            if (current.makespan < sol.makespan) sol = current;
        }
    }
    return accepted;
}

using Chromosome = std::vector<int>; // zero-based job IDs, each repeated M times

Chromosome random_chromosome(const Instance& inst) {
    Chromosome genes;
    genes.reserve(inst.total_operations);
    for (int job = 0; job < inst.N; ++job)
        for (int op = 0; op < inst.M; ++op) genes.push_back(job);
    std::shuffle(genes.begin(), genes.end(), rng_engine);
    return genes;
}

Solution decode_chromosome(const Instance& inst, const Chromosome& genes) {
    if (genes.size() != static_cast<std::size_t>(inst.total_operations))
        throw std::invalid_argument("Invalid chromosome length");
    Solution sol(&inst);
    std::vector<int> count(inst.N), machine_count(inst.M + 1);
    for (int job : genes) {
        if (job < 0 || job >= inst.N || count[job] >= inst.M)
            throw std::invalid_argument("Invalid chromosome job multiplicity");
        const int op = job * inst.M + ++count[job];
        const int machine = inst.op_machine_id[op];
        sol.machine_sequence[machine][++machine_count[machine]] = op;
    }
    if (!recompute_schedule(sol)) throw std::runtime_error("Chromosome decoded to an invalid schedule");
    return sol;
}

// Serial schedule generation: put a priority operation in its earliest machine
// gap after its job predecessor, for initialization or active decoding.
Solution decode_active_chromosome(const Instance& inst, const Chromosome& genes) {
    if (genes.size() != static_cast<std::size_t>(inst.total_operations))
        throw std::invalid_argument("Invalid chromosome length");
    struct Interval { int op; int start; int end; };
    std::vector<std::vector<Interval>> intervals(inst.M + 1);
    std::vector<int> count(inst.N), ends(inst.total_operations + 1);
    for (int job : genes) {
        if (job < 0 || job >= inst.N || count[job] >= inst.M)
            throw std::invalid_argument("Invalid chromosome job multiplicity");
        const int op = job * inst.M + ++count[job];
        const int machine = inst.op_machine_id[op];
        const int duration = inst.op_proc_time[op];
        int start = ends[inst.job_predecessor[op]];
        auto& row = intervals[machine];
        std::size_t position = 0;
        while (position < row.size() && start + duration > row[position].start) {
            start = std::max(start, row[position].end);
            ++position;
        }
        ends[op] = start + duration;
        row.insert(row.begin() + position, {op, start, ends[op]});
    }
    Solution sol(&inst);
    for (int machine = 1; machine <= inst.M; ++machine)
        for (int position = 0; position < inst.N; ++position)
            sol.machine_sequence[machine][position + 1] = intervals[machine][position].op;
    // Zero-duration ties may produce cyclic precedence despite equal times.
    // The append decoder preserves a feasible topological order in that case.
    if (!recompute_schedule(sol)) return decode_chromosome(inst, genes);
    return sol;
}

Chromosome initial_chromosome(const Instance& inst, const std::string& strategy) {
    if (strategy != "active_job") return random_chromosome(inst);
    std::vector<int> jobs(inst.N);
    for (int job = 0; job < inst.N; ++job) jobs[job] = job;
    std::shuffle(jobs.begin(), jobs.end(), rng_engine);
    Chromosome genes;
    genes.reserve(inst.total_operations);
    for (int job : jobs)
        for (int operation = 0; operation < inst.M; ++operation) genes.push_back(job);
    return genes;
}

// Lamarckian inheritance: a topological order reproduces ALL machine orders
// after local improvement, avoiding loss of the learned phenotype at mating.
Chromosome encode_solution(const Solution& sol, const std::string& strategy = "fifo") {
    const bool random_order = strategy == "random";
    const bool time_order = strategy == "start";
    const bool stack_order = strategy == "lifo";
    if (!random_order && !time_order && !stack_order && strategy != "fifo")
        throw std::invalid_argument("Unknown inheritance encoding");
    const auto& inst = *sol.instance;
    std::vector<int> indegree(inst.total_operations + 1), queue;
    Chromosome genes;
    for (int op = 1; op <= inst.total_operations; ++op) {
        indegree[op] = (sol.getJobPred(op) != 0) + (sol.getMachPred(op) != 0);
        if (indegree[op] == 0) queue.push_back(op);
    }
    for (std::size_t head = 0; head < queue.size(); ++head) {
        std::size_t chosen = head;
        if (random_order) chosen += random_int(static_cast<int>(queue.size() - head)) - 1;
        else if (stack_order) chosen = queue.size() - 1;
        else if (time_order) {
            for (std::size_t position = head + 1; position < queue.size(); ++position)
                if (std::make_pair(sol.op_start_time[queue[position]], queue[position]) <
                    std::make_pair(sol.op_start_time[queue[chosen]], queue[chosen])) chosen = position;
        }
        std::swap(queue[head], queue[chosen]);
        const int op = queue[head];
        genes.push_back((op - 1) / inst.M);
        for (int next : {sol.getJobSucc(op), sol.getMachSucc(op)})
            if (next != 0 && --indegree[next] == 0) queue.push_back(next);
    }
    if (genes.size() != static_cast<std::size_t>(inst.total_operations))
        throw std::runtime_error("Cannot encode a cyclic schedule");
    return genes;
}

// Job-based precedence-preserving crossover: keep a random nonempty proper
// job subset from parent A; fill remaining positions in parent B's order.
Chromosome crossover_chromosomes(const Chromosome& a, const Chromosome& b, int jobs) {
    if (jobs < 2) return a;
    std::vector<int> order(jobs);
    for (int j = 0; j < jobs; ++j) order[j] = j;
    std::shuffle(order.begin(), order.end(), rng_engine);
    std::vector<char> chosen(jobs, false);
    const int keep = random_int(jobs - 1);
    for (int j = 0; j < keep; ++j) chosen[order[j]] = true;
    Chromosome child(a.size(), -1);
    for (std::size_t pos = 0; pos < a.size(); ++pos)
        if (chosen[a[pos]]) child[pos] = a[pos];
    std::size_t pos = 0;
    for (int job : b) {
        if (chosen[job]) continue;
        while (child[pos] != -1) ++pos;
        child[pos++] = job;
    }
    return child;
}

void mutate_chromosome(Chromosome& genes, int swaps = 1, double span = 1.0) {
    if (genes.size() < 2) return;
    const int size = static_cast<int>(genes.size());
    for (int step = 0; step < swaps; ++step) {
        const int first = random_int(size) - 1;
        const int radius = std::max(1, static_cast<int>(std::ceil(size * span)));
        const int low = span >= 1.0 ? 0 : std::max(0, first - radius);
        const int high = span >= 1.0 ? size - 1 : std::min(size - 1, first + radius);
        int second = low + random_int(high - low + 1) - 1;
        for (int trial = 0; trial < high - low + 1 && genes[first] == genes[second]; ++trial)
            second = low + (second - low + 1) % (high - low + 1);
        std::swap(genes[first], genes[second]);
    }
}

struct GAIndividual {
    Chromosome genes;
    int makespan;
};

SolveResult solve_ga(const Instance& inst, const GAConfig& cfg, double time_limit,
                     int lower_bound, NeighborhoodFunction neighborhood = generate_neighbors) {
    if (cfg.population_size < 2 || cfg.elite_size < 1 || cfg.elite_size >= cfg.population_size ||
        cfg.tournament_size < 1 || cfg.local_search_steps < 0 || cfg.max_generations < 0 ||
        !std::isfinite(cfg.crossover_rate) || cfg.crossover_rate < 0 || cfg.crossover_rate > 1 ||
        !std::isfinite(cfg.mutation_rate) || cfg.mutation_rate < 0 || cfg.mutation_rate > 1 ||
        (cfg.initialization != "random" && cfg.initialization != "active" && cfg.initialization != "active_job") ||
        (cfg.decoder != "append" && cfg.decoder != "active") ||
        (cfg.encoding != "fifo" && cfg.encoding != "random" && cfg.encoding != "start" && cfg.encoding != "lifo") ||
        cfg.mutation_swaps < 1 || !std::isfinite(cfg.mutation_span) || cfg.mutation_span <= 0 || cfg.mutation_span > 1 ||
        cfg.plateau_steps < 0 || cfg.candidate_limit < 0 ||
        (cfg.mutation_operator != "chromosome" && cfg.mutation_operator != "neighborhood") ||
        (cfg.local_search_mode != "descent" && cfg.local_search_mode != "annealing") ||
        !std::isfinite(cfg.ls_temperature) || cfg.ls_temperature <= 0 ||
        !std::isfinite(cfg.ls_final_temperature_ratio) || cfg.ls_final_temperature_ratio <= 0 ||
        cfg.ls_final_temperature_ratio > 1)
        throw std::invalid_argument("Invalid GA parameters");
    const double start = process_cpu_seconds();
    const double deadline = start + time_limit;
    SolveResult result;
    result.scaffold = "ga";
    result.ga_config = cfg;
    result.best_makespan = std::numeric_limits<int>::max();
    std::vector<GAIndividual> population;
    auto evaluate = [&](const Chromosome& genes, int generation, bool initial = false, bool mutate = false) {
        Solution sol = cfg.decoder == "active" || (initial && cfg.initialization != "random")
            ? decode_active_chromosome(inst, genes) : decode_chromosome(inst, genes);
        ++result.decoded_solutions;
        if (mutate) result.mutation_moves += mutate_schedule(sol, neighborhood, cfg.mutation_swaps, deadline);
        if (cfg.local_search_mode == "annealing")
            annealing_local_search(sol, neighborhood, cfg.local_search_steps, deadline,
                                   lower_bound, result.local_search, cfg.ls_temperature, cfg.candidate_limit,
                                   cfg.ls_final_temperature_ratio);
        else greedy_local_search(sol, neighborhood, cfg.local_search_steps, deadline,
                                 lower_bound, result.local_search, cfg.plateau_steps, cfg.candidate_limit);
        // Restore an active phenotype after greedy insertion search, so its
        // inherited priority chromosome reproduces the cached fitness. The
        // original topological order admits a non-worsening active schedule.
        Chromosome inherited = encode_solution(sol, cfg.encoding);
        if (cfg.decoder == "active") {
            Solution compacted = decode_active_chromosome(inst, inherited);
            if (compacted.makespan > sol.makespan)
                throw std::runtime_error("Active compaction worsened a feasible schedule");
            sol = std::move(compacted);
            inherited = encode_solution(sol, cfg.encoding);
        }
        if (sol.makespan < result.best_makespan) {
            result.best_solution = sol;
            result.best_makespan = sol.makespan;
            result.best_cpu_seconds = process_cpu_seconds() - start;
            result.best_iteration = generation;
        }
        return GAIndividual{std::move(inherited), sol.makespan};
    };
    // Always return one feasible schedule even if parsing consumed the budget.
    population.push_back(evaluate(initial_chromosome(inst, cfg.initialization), 0, true));
    for (int i = 1; i < cfg.population_size && process_cpu_seconds() < deadline &&
                    result.best_makespan > lower_bound; ++i)
        population.push_back(evaluate(initial_chromosome(inst, cfg.initialization), 0, true));
    const auto less = [](const GAIndividual& a, const GAIndividual& b) {
        return a.makespan != b.makespan ? a.makespan < b.makespan : a.genes < b.genes;
    };
    auto tournament = [&]() -> const GAIndividual& {
        int best = random_int(static_cast<int>(population.size())) - 1;
        for (int k = 1; k < cfg.tournament_size; ++k) {
            const int next = random_int(static_cast<int>(population.size())) - 1;
            if (less(population[next], population[best])) best = next;
        }
        return population[best];
    };
    auto probability = [](double p) {
        return std::generate_canonical<double, 53>(rng_engine) < p;
    };
    while (process_cpu_seconds() < deadline && result.best_makespan > lower_bound &&
           (cfg.max_generations == 0 || result.total_iterations < cfg.max_generations)) {
        std::sort(population.begin(), population.end(), less);
        std::vector<GAIndividual> next;
        const int elites = std::min(cfg.elite_size, static_cast<int>(population.size()));
        next.insert(next.end(), population.begin(), population.begin() + elites);
        const int generation = result.total_iterations + 1;
        while (static_cast<int>(next.size()) < cfg.population_size &&
               process_cpu_seconds() < deadline && result.best_makespan > lower_bound) {
            Chromosome child = tournament().genes;
            if (probability(cfg.crossover_rate))
                child = crossover_chromosomes(child, tournament().genes, inst.N);
            const bool mutate = probability(cfg.mutation_rate);
            if (mutate && cfg.mutation_operator == "chromosome")
                mutate_chromosome(child, cfg.mutation_swaps, cfg.mutation_span);
            next.push_back(evaluate(child, generation, false, mutate && cfg.mutation_operator == "neighborhood"));
        }
        population = std::move(next);
        result.total_iterations = generation;
    }
    result.total_cpu_seconds = process_cpu_seconds() - start;
    return result;
}


SolveResult solve(const Instance& inst, Solution& sol, SearchState& state, double time_limit, int lower_bound=0) {
    int minorPerturbMaxNoImprove = 200;
    int majorPerturbMaxNoImprove = 100000;
    int minorPerturbSteps = 2;
    int majorPerturbSteps = 10;

    int iter = 0;
    int noImprove = 0;
	int best_makespan = sol.makespan;
    int bestIter = 0;
    const double startTime = process_cpu_seconds();
    double bestTime = 0.0;
    Solution best_solution = sol;

    while (process_cpu_seconds() - startTime < time_limit && best_makespan > lower_bound) {

        auto blocks = calculate_blocks(sol);
        calculate_q_value(sol);
        tabu_search(sol, blocks, state);

        if (sol.makespan < best_makespan) {        // update best solution
            bestTime = process_cpu_seconds() - startTime;
            noImprove = 0;
            best_makespan = sol.makespan;
            bestIter = iter;
            best_solution = sol;
        } else {
            noImprove++;
            if (noImprove % minorPerturbMaxNoImprove == 0) {   	// minor perturb
                random_move(sol, state, minorPerturbSteps);
                
                if (noImprove == majorPerturbMaxNoImprove) { 	// major pertueb and reset hash
                    random_move(sol, state, majorPerturbSteps);
                    noImprove = 0;
                    state.clear_tabu();
                }
            }
        }
        ++iter;
    }

    const double totalTime = process_cpu_seconds() - startTime;
    SolveResult result;
    result.best_solution = std::move(best_solution);
    result.best_makespan = best_makespan;
    result.best_cpu_seconds = bestTime;
    result.best_iteration = bestIter;
    result.total_cpu_seconds = totalTime;
    result.total_iterations = iter;
    return result;
}

void write_json_solution(
    const SolveResult& result,
    const std::string& output_path,
    unsigned seed,
    double wall_seconds
) {
    const Solution& sol = result.best_solution;
    if (sol.instance == nullptr) {
        throw std::runtime_error("Cannot write a solution without an instance.");
    }

    const std::filesystem::path destination(output_path);
    const std::filesystem::path temporary = destination.string() + ".tmp";
    std::ofstream out(temporary, std::ios::trunc);
    if (!out.is_open()) {
        throw std::runtime_error("cannot open JSON solution output: " + output_path);
    }

    const Instance& inst = *sol.instance;
    out << std::fixed << std::setprecision(6);
    out << "{\n  \"makespan\": " << result.best_makespan
        << ",\n  \"time_s\": " << result.best_cpu_seconds
        << ",\n  \"cpu_s\": " << result.total_cpu_seconds
        << ",\n  \"wall_s\": " << wall_seconds
        << ",\n  \"iterations\": " << result.total_iterations
        << ",\n  \"best_iteration\": " << result.best_iteration
        << ",\n  \"seed\": " << seed;
    if (result.scaffold == "ga") {
        const auto& cfg = result.ga_config;
        const auto& ls = result.local_search;
        out << ",\n  \"scaffold\": \"ga\",\n  \"ga_config\": {"
            << "\"population_size\": " << cfg.population_size
            << ", \"elite_size\": " << cfg.elite_size
            << ", \"tournament_size\": " << cfg.tournament_size
            << ", \"local_search_steps\": " << cfg.local_search_steps
            << ", \"max_generations\": " << cfg.max_generations
            << ", \"crossover_rate\": " << cfg.crossover_rate
            << ", \"mutation_rate\": " << cfg.mutation_rate
            << ", \"initialization\": \"" << cfg.initialization << "\""
            << ", \"decoder\": \"" << cfg.decoder << "\""
            << ", \"encoding\": \"" << cfg.encoding << "\""
            << ", \"mutation_swaps\": " << cfg.mutation_swaps
            << ", \"mutation_span\": " << cfg.mutation_span
            << ", \"plateau_steps\": " << cfg.plateau_steps
            << ", \"candidate_limit\": " << cfg.candidate_limit
            << ", \"mutation_operator\": \"" << cfg.mutation_operator << "\""
            << ", \"local_search_mode\": \"" << cfg.local_search_mode << "\""
            << ", \"ls_temperature\": " << cfg.ls_temperature
            << ", \"ls_final_temperature_ratio\": " << cfg.ls_final_temperature_ratio << "}"
            << ",\n  \"decoded_solutions\": " << result.decoded_solutions
            << ",\n  \"mutation_moves\": " << result.mutation_moves
            << ",\n  \"local_search\": {\"passes\": " << ls.passes
            << ", \"candidates\": " << ls.candidates
            << ", \"accepted\": " << ls.accepted
            << ", \"rejected\": " << ls.rejected
            << ", \"neutral\": " << ls.neutral
            << ", \"uphill\": " << ls.uphill << "}";
    }
    out << ",\n  \"machine_orders\": [\n";
    for (int machine = 1; machine <= inst.M; ++machine) {
        out << "    [";
        for (int pos = 1; pos <= inst.N; ++pos) {
            if (pos > 1) out << ", ";
            out << sol.machine_sequence[machine][pos] - 1;
        }
        out << "]" << (machine == inst.M ? "\n" : ",\n");
    }
    out << "  ]\n}\n";
    out.close();
    std::filesystem::rename(temporary, destination);
}


int main(int argc, char** argv)
{
    try {
#ifdef JSP_DEFAULT_SCAFFOLD_GA
        std::string scaffold = "ga";
#else
        std::string scaffold = "ts";
#endif
        GAConfig ga;
        std::vector<std::string> positional;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                std::cout << "Usage: " << argv[0]
                    << " <instance_json> <seconds> <seed> <output_json> <lower_bound> [options]\n"
                    << "   or: " << argv[0] << " <instance_txt> <lower_bound> <seconds> <seed> [options]\n"
                    << "Options: --scaffold ts|ga --population N --elite N --tournament N\n"
                    << "         --ls-steps N --generations N --crossover-rate P --mutation-rate P\n"
                    << "         --initialization random|active|active_job\n"
                    << "         --decoder append|active\n"
                    << "         --encoding fifo|random|start|lifo --mutation-swaps N --mutation-span P\n"
                    << "         --plateau-steps N --candidate-limit N\n"
                    << "         --mutation-operator chromosome|neighborhood\n"
                    << "         --ls-mode descent|annealing --ls-temperature R\n"
                    << "         --ls-final-temperature-ratio R\n"
                    << "GA defaults to strict descent; annealing inherits its best visited schedule.\n";
                return 0;
            }
            if (arg.rfind("--", 0) != 0) {
                positional.push_back(arg);
                continue;
            }
            if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + arg);
            const std::string value = argv[++i];
            if (arg == "--scaffold") scaffold = value;
            else if (arg == "--population") ga.population_size = std::stoi(value);
            else if (arg == "--elite") ga.elite_size = std::stoi(value);
            else if (arg == "--tournament") ga.tournament_size = std::stoi(value);
            else if (arg == "--ls-steps") ga.local_search_steps = std::stoi(value);
            else if (arg == "--generations") ga.max_generations = std::stoi(value);
            else if (arg == "--crossover-rate") ga.crossover_rate = std::stod(value);
            else if (arg == "--mutation-rate") ga.mutation_rate = std::stod(value);
            else if (arg == "--initialization") ga.initialization = value;
            else if (arg == "--decoder") ga.decoder = value;
            else if (arg == "--encoding") ga.encoding = value;
            else if (arg == "--mutation-swaps") ga.mutation_swaps = std::stoi(value);
            else if (arg == "--mutation-span") ga.mutation_span = std::stod(value);
            else if (arg == "--plateau-steps") ga.plateau_steps = std::stoi(value);
            else if (arg == "--candidate-limit") ga.candidate_limit = std::stoi(value);
            else if (arg == "--mutation-operator") ga.mutation_operator = value;
            else if (arg == "--ls-mode") ga.local_search_mode = value;
            else if (arg == "--ls-temperature") ga.ls_temperature = std::stod(value);
            else if (arg == "--ls-final-temperature-ratio") ga.ls_final_temperature_ratio = std::stod(value);
            else throw std::invalid_argument("Unknown option: " + arg);
        }
        if (positional.size() != 4 && positional.size() != 5)
            throw std::invalid_argument("Expected four text-mode or five JSON-mode arguments; use --help");
        if (scaffold != "ts" && scaffold != "ga") throw std::invalid_argument("Unknown scaffold: " + scaffold);
#ifdef JSP_NATIVE_NEIGHBORHOOD
        if (scaffold != "ga") throw std::invalid_argument("Native neighborhoods require --scaffold ga");
#endif
        const bool framework_mode = positional.size() == 4;
        const std::string input_path = positional[0];
        const double time_limit = std::stod(positional[framework_mode ? 2 : 1]);
        const unsigned seed = static_cast<unsigned>(std::stoul(positional[framework_mode ? 3 : 2]));
        const std::string output_path = framework_mode ? "" : positional[3];
        const int lower_bound = std::stoi(positional[framework_mode ? 1 : 4]);
        if (lower_bound < 0 || !std::isfinite(time_limit) || time_limit <= 0)
            throw std::invalid_argument("invalid lower bound or time budget");

        const auto wall_start = std::chrono::steady_clock::now();
        const double cpu_start = process_cpu_seconds();
        rng_engine.seed(seed);
        Instance inst;
        read_json_instance(inst, input_path);
        SolveResult result;
        if (scaffold == "ga") {
            const double initialization_cpu = process_cpu_seconds() - cpu_start;
            result = solve_ga(inst, ga, std::max(0.0, time_limit - initialization_cpu), lower_bound);
            result.best_cpu_seconds += initialization_cpu;
        } else {
            Solution sol(&inst);
            SearchState state(inst.total_operations);
            search_state = &state;
            random_initialize(sol);
            const double initialization_cpu = process_cpu_seconds() - cpu_start;
            result = solve(inst, sol, state, std::max(0.0, time_limit - initialization_cpu), lower_bound);
            result.best_cpu_seconds += initialization_cpu;
            search_state = nullptr;
        }
        result.total_cpu_seconds = process_cpu_seconds() - cpu_start;
        const double wall_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - wall_start).count();
        if (!framework_mode) write_json_solution(result, output_path, seed, wall_seconds);
        std::cout << input_path << '\t' << result.best_makespan << '\t'
                  << result.best_cpu_seconds << '\t'
                  << (framework_mode ? result.total_iterations : result.best_iteration)
                  << '\t' << (framework_mode ? 1U : seed) << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
