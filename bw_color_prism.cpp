// BW-COLOR-PRISM: Clean-Room Native C++20/OpenMP Solver for Official DIMACS Graph Coloring
// Modes:
//   dsatur         - Multi-Start Randomized Brelaz DSATUR
//   rlf            - Multi-Start Leighton Recursive Largest First (RLF)
//   tabucol        - Multi-Start Adaptive TabuCol (Hertz & de Werra / Galinier & Hao)
//   bw_color_prism - Hybrid Evolutionary GPX2 + Exact Kempe-Chain Swaps + Adaptive TabuCol +
//                    Stochastic Conflict-Degree MIS Peeling + Dynamic Conflict-Frequency Perturbation
//                    + Cooperative OpenMP Island Descent
//
// Compile: g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra bw_color_prism.cpp -o bw_color_prism

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gcol {

using Clock = std::chrono::steady_clock;

inline double elapsed_sec(Clock::time_point t0) {
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

struct XorShift64 {
    uint64_t s;
    explicit XorShift64(uint64_t seed = 0x9e3779b97f4a7c15ULL)
        : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    inline uint64_t next_u64() {
        uint64_t x = s;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        return s = x;
    }
    inline int next_int(int n) {
        return static_cast<int>(next_u64() % static_cast<uint64_t>(n));
    }
    inline double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct Graph {
    int N = 0;
    int M = 0;
    std::vector<std::vector<int>> adj;
    std::vector<int> deg;
    std::vector<std::pair<int, int>> edges;
    int words_per_row = 0;
    std::vector<uint64_t> adj_bits; // N * words_per_row

    inline bool has_edge(int u, int v) const {
        return (adj_bits[static_cast<size_t>(u) * words_per_row + (v >> 6)] >> (v & 63)) & 1ULL;
    }

    bool load_dimacs(const std::string& path) {
        std::ifstream in(path);
        if (!in) return false;
        std::string line;
        N = 0;
        std::vector<std::pair<int, int>> raw_edges;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == 'c') continue;
            if (line[0] == 'p') {
                std::istringstream iss(line);
                std::string p, fmt;
                int m_hdr = 0;
                if (iss >> p >> fmt >> N >> m_hdr) {
                    raw_edges.reserve(static_cast<size_t>(m_hdr));
                }
            } else if (line[0] == 'e') {
                std::istringstream iss(line);
                char e_ch;
                int u = 0, v = 0;
                if (iss >> e_ch >> u >> v) {
                    --u;
                    --v;
                    if (u != v && u >= 0 && v >= 0) {
                        if (u > v) std::swap(u, v);
                        raw_edges.emplace_back(u, v);
                    }
                }
            }
        }
        if (N <= 0) return false;
        std::sort(raw_edges.begin(), raw_edges.end());
        raw_edges.erase(std::unique(raw_edges.begin(), raw_edges.end()), raw_edges.end());

        edges.clear();
        adj.assign(N, {});
        words_per_row = (N + 63) / 64;
        adj_bits.assign(static_cast<size_t>(N) * words_per_row, 0ULL);

        for (const auto& [u, v] : raw_edges) {
            if (u >= N || v >= N) return false;
            edges.emplace_back(u, v);
            adj[u].push_back(v);
            adj[v].push_back(u);
            adj_bits[static_cast<size_t>(u) * words_per_row + (v >> 6)] |= (1ULL << (v & 63));
            adj_bits[static_cast<size_t>(v) * words_per_row + (u >> 6)] |= (1ULL << (u & 63));
        }
        M = static_cast<int>(edges.size());
        deg.resize(N);
        for (int i = 0; i < N; ++i) deg[i] = static_cast<int>(adj[i].size());
        return true;
    }
};

// Normalize color labels to 0..K-1 and verify 0 monochromatic edges
bool verify_and_normalize(const Graph& g, std::vector<int>& col, int& out_k) {
    if (static_cast<int>(col.size()) != g.N) return false;
    int max_c = -1;
    for (int c : col) {
        if (c < 0) return false;
        if (c > max_c) max_c = c;
    }
    std::vector<int> remap(max_c + 1, -1);
    int k = 0;
    for (int i = 0; i < g.N; ++i) {
        int c = col[i];
        if (remap[c] == -1) remap[c] = k++;
        col[i] = remap[c];
    }
    for (const auto& [u, v] : g.edges) {
        if (col[u] == col[v]) return false;
    }
    out_k = k;
    return true;
}

// ============================================================================
// Arm 1: Randomized Brelaz DSATUR
// ============================================================================
int run_dsatur_once(const Graph& g, XorShift64& rng, bool deterministic, std::vector<int>& col) {
    const int N = g.N;
    col.assign(N, -1);
    std::vector<int> sat(N, 0);
    std::vector<int> uncol_deg = g.deg;
    std::vector<uint32_t> tie(N);
    for (int i = 0; i < N; ++i) tie[i] = deterministic ? static_cast<uint32_t>(i) : static_cast<uint32_t>(rng.next_u64());

    // Compact color-usage bitset per vertex (up to 512 colors, fallback vector if > 512)
    const int max_words = std::max(8, (N + 63) / 64);
    std::vector<uint64_t> used_bits(static_cast<size_t>(N) * max_words, 0ULL);
    int k_used = 0;

    for (int step = 0; step < N; ++step) {
        int best_v = -1;
        for (int v = 0; v < N; ++v) {
            if (col[v] != -1) continue;
            if (best_v == -1) {
                best_v = v;
            } else if (sat[v] != sat[best_v]) {
                if (sat[v] > sat[best_v]) best_v = v;
            } else if (uncol_deg[v] != uncol_deg[best_v]) {
                if (uncol_deg[v] > uncol_deg[best_v]) best_v = v;
            } else if (tie[v] < tie[best_v]) {
                best_v = v;
            }
        }
        // Smallest unused color for best_v
        const uint64_t* ub = used_bits.data() + static_cast<size_t>(best_v) * max_words;
        int chosen = 0;
        while (chosen < k_used && ((ub[chosen >> 6] >> (chosen & 63)) & 1ULL)) ++chosen;
        if (chosen == k_used) ++k_used;
        col[best_v] = chosen;

        int w_idx = chosen >> 6;
        uint64_t mask = 1ULL << (chosen & 63);
        for (int u : g.adj[best_v]) {
            if (col[u] == -1) {
                --uncol_deg[u];
                uint64_t& word = used_bits[static_cast<size_t>(u) * max_words + w_idx];
                if ((word & mask) == 0ULL) {
                    word |= mask;
                    ++sat[u];
                }
            }
        }
    }
    return k_used;
}

// ============================================================================
// Arm 2: Leighton Recursive Largest First (RLF) + Stochastic RCL
// ============================================================================
int run_rlf_once(const Graph& g, XorShift64& rng, bool deterministic, std::vector<int>& col) {
    const int N = g.N;
    col.assign(N, -1);
    std::vector<int> uncolored;
    uncolored.reserve(N);
    for (int i = 0; i < N; ++i) uncolored.push_back(i);

    std::vector<int> deg_u = g.deg;
    std::vector<int> deg_w(N, 0);
    std::vector<uint8_t> state(N, 1); // 0=colored, 1=in U (candidate), 2=in W (blocked this color)
    std::vector<int> U_list, W_list;
    U_list.reserve(N);
    W_list.reserve(N);

    int k = 0;
    while (!uncolored.empty()) {
        U_list = uncolored;
        W_list.clear();
        for (int v : U_list) {
            state[v] = 1;
            deg_w[v] = 0;
        }

        // Seed vertex: max deg_u in U (top-3 RCL if randomized)
        int seed_v = U_list[0];
        if (deterministic || U_list.size() <= 3) {
            for (int v : U_list) {
                if (deg_u[v] > deg_u[seed_v]) seed_v = v;
            }
        } else {
            int top3[3] = {-1, -1, -1};
            for (int v : U_list) {
                for (int r = 0; r < 3; ++r) {
                    if (top3[r] == -1 || deg_u[v] > deg_u[top3[r]]) {
                        for (int s = 2; s > r; --s) top3[s] = top3[s - 1];
                        top3[r] = v;
                        break;
                    }
                }
            }
            int valid_cnt = 0;
            while (valid_cnt < 3 && top3[valid_cnt] != -1) ++valid_cnt;
            seed_v = top3[rng.next_int(valid_cnt)];
        }

        auto add_to_color = [&](int v) {
            col[v] = k;
            state[v] = 0;
            // Move all neighbors in U into W
            for (int u : g.adj[v]) {
                if (state[u] == 1) {
                    state[u] = 2;
                    W_list.push_back(u);
                    // u moved from U to W: update deg_u and deg_w of u's neighbors in U
                    for (int w : g.adj[u]) {
                        if (state[w] == 1) {
                            --deg_u[w];
                            ++deg_w[w];
                        }
                    }
                }
            }
        };

        add_to_color(seed_v);

        while (true) {
            int best_v = -1;
            int best_dw = -1;
            int best_du = std::numeric_limits<int>::max();
            int ties = 0;
            for (int v : U_list) {
                if (state[v] != 1) continue;
                int dw = deg_w[v];
                int du = deg_u[v];
                if (dw > best_dw || (dw == best_dw && du < best_du)) {
                    best_v = v;
                    best_dw = dw;
                    best_du = du;
                    ties = 1;
                } else if (dw == best_dw && du == best_du && !deterministic) {
                    ++ties;
                    if (rng.next_int(ties) == 0) best_v = v;
                }
            }
            if (best_v == -1) break;
            add_to_color(best_v);
        }

        // Next uncolored set is W_list; restore deg_u for W_list
        uncolored.swap(W_list);
        for (int v : uncolored) {
            int du = 0;
            for (int u : g.adj[v]) {
                if (state[u] == 2) ++du;
            }
            deg_u[v] = du;
        }
        ++k;
    }
    return k;
}

// ============================================================================
// Stochastic Conflict-Degree MIS Peeling (1-2 Swap Enlarged Independent Sets)
// Extracts extra-large maximal independent sets for high-density / large graphs
// ============================================================================
int run_mis_peeling_once(const Graph& g, XorShift64& rng, std::vector<int>& col) {
    const int N = g.N;
    col.assign(N, -1);
    std::vector<uint8_t> alive(N, 1);
    std::vector<int> rem;
    rem.reserve(N);
    for (int i = 0; i < N; ++i) rem.push_back(i);

    std::vector<int> rem_deg = g.deg;
    std::vector<int> is_conflict(N, 0);
    std::vector<uint8_t> in_is(N, 0);
    std::vector<int> is_verts;
    is_verts.reserve(N);

    int k = 0;
    while (!rem.empty()) {
        is_verts.clear();
        for (int v : rem) {
            is_conflict[v] = 0;
            in_is[v] = 0;
        }

        // Greedy minimum remaining degree (with randomized top-4 selection)
        std::vector<int> cand = rem;
        while (!cand.empty()) {
            // Find top-4 minimum rem_deg vertices in cand
            int top[4] = {-1, -1, -1, -1};
            int ntop = 0;
            for (int v : cand) {
                if (is_conflict[v] > 0) continue;
                int dv = rem_deg[v];
                int pos = ntop;
                while (pos > 0 && dv < rem_deg[top[pos - 1]]) {
                    if (pos < 4) top[pos] = top[pos - 1];
                    --pos;
                }
                if (pos < 4) {
                    top[pos] = v;
                    if (ntop < 4) ++ntop;
                }
            }
            if (ntop == 0) break;
            int pick = top[rng.next_int(ntop)];
            in_is[pick] = 1;
            is_verts.push_back(pick);
            for (int u : g.adj[pick]) {
                if (alive[u]) ++is_conflict[u];
            }
            // Compact cand
            size_t wr = 0;
            for (size_t i = 0; i < cand.size(); ++i) {
                int v = cand[i];
                if (!in_is[v] && is_conflict[v] == 0) cand[wr++] = v;
            }
            cand.resize(wr);
        }

        // 1-2 Swap Local Enlargement: if removing 1 vertex x from IS frees >= 2 non-adjacent vertices!
        bool improved = true;
        int swap_guard = 0;
        while (improved && swap_guard < 12) {
            improved = false;
            ++swap_guard;
            for (size_t idx = 0; idx < is_verts.size(); ++idx) {
                int x = is_verts[idx];
                // Find alive vertices blocked ONLY by x (is_conflict[u] == 1 and adj to x)
                int tight_a = -1, tight_b = -1;
                for (int u : g.adj[x]) {
                    if (alive[u] && !in_is[u] && is_conflict[u] == 1) {
                        if (tight_a == -1) {
                            tight_a = u;
                        } else if (!g.has_edge(tight_a, u)) {
                            tight_b = u;
                            break;
                        }
                    }
                }
                if (tight_a != -1 && tight_b != -1) {
                    // Execute 1-2 swap: remove x, add tight_a and tight_b!
                    in_is[x] = 0;
                    for (int u : g.adj[x]) if (alive[u]) --is_conflict[u];
                    is_verts[idx] = tight_a;
                    in_is[tight_a] = 1;
                    for (int u : g.adj[tight_a]) if (alive[u]) ++is_conflict[u];
                    is_verts.push_back(tight_b);
                    in_is[tight_b] = 1;
                    for (int u : g.adj[tight_b]) if (alive[u]) ++is_conflict[u];
                    improved = true;
                    break;
                }
            }
        }

        for (int v : is_verts) {
            col[v] = k;
            alive[v] = 0;
            for (int u : g.adj[v]) {
                if (alive[u]) --rem_deg[u];
            }
        }
        size_t wr = 0;
        for (size_t i = 0; i < rem.size(); ++i) {
            if (alive[rem[i]]) rem[wr++] = rem[i];
        }
        rem.resize(wr);
        ++k;
    }
    return k;
}

// ============================================================================
// Fast O(deg) Incremental TabuCol + Exact Kempe-Chain Swaps + Dynamic Freq Perturb
// ============================================================================
struct TabuState {
    const Graph& g;
    int K = 0;
    std::vector<int> col;
    std::vector<int32_t> gamma; // N * K
    std::vector<int> conf_list;
    std::vector<int> conf_pos;
    std::vector<int> tabu_until; // N * K
    std::vector<int> freq;       // conflict frequency weight per vertex
    int F = 0;

    // Reusable Kempe BFS buffers
    std::vector<int> k_mark;
    int k_stamp = 0;
    std::vector<int> k_queue;

    TabuState(const Graph& graph, int k_colors)
        : g(graph),
          K(k_colors),
          col(graph.N, 0),
          gamma(static_cast<size_t>(graph.N) * k_colors, 0),
          conf_pos(graph.N, -1),
          tabu_until(static_cast<size_t>(graph.N) * k_colors, 0),
          freq(graph.N, 0),
          k_mark(graph.N, 0) {
        conf_list.reserve(graph.N);
        k_queue.reserve(graph.N);
    }

    inline void add_conf(int v) {
        if (conf_pos[v] == -1) {
            conf_pos[v] = static_cast<int>(conf_list.size());
            conf_list.push_back(v);
        }
    }

    inline void rem_conf(int v) {
        int pos = conf_pos[v];
        if (pos != -1) {
            int last = conf_list.back();
            conf_list[pos] = last;
            conf_pos[last] = pos;
            conf_list.pop_back();
            conf_pos[v] = -1;
        }
    }

    void init_from(const std::vector<int>& init_col) {
        col = init_col;
        std::fill(gamma.begin(), gamma.end(), 0);
        std::fill(conf_pos.begin(), conf_pos.end(), -1);
        std::fill(tabu_until.begin(), tabu_until.end(), 0);
        std::fill(freq.begin(), freq.end(), 0);
        conf_list.clear();
        F = 0;
        for (const auto& [u, v] : g.edges) {
            int cu = col[u];
            int cv = col[v];
            ++gamma[static_cast<size_t>(u) * K + cv];
            ++gamma[static_cast<size_t>(v) * K + cu];
            if (cu == cv) ++F;
        }
        for (int v = 0; v < g.N; ++v) {
            if (gamma[static_cast<size_t>(v) * K + col[v]] > 0) {
                add_conf(v);
            }
        }
    }

    inline void apply_move(int v, int new_c) {
        int old_c = col[v];
        if (old_c == new_c) return;
        const size_t base_v = static_cast<size_t>(v) * K;
        F += gamma[base_v + new_c] - gamma[base_v + old_c];
        col[v] = new_c;
        if (gamma[base_v + new_c] > 0) add_conf(v);
        else rem_conf(v);

        for (int u : g.adj[v]) {
            const size_t base_u = static_cast<size_t>(u) * K;
            int g_old = --gamma[base_u + old_c];
            int g_new = ++gamma[base_u + new_c];
            int cu = col[u];
            if (cu == old_c && g_old == 0) rem_conf(u);
            else if (cu == new_c && g_new == 1) add_conf(u);
        }
    }

    // Exact Kempe-Chain (c1 <-> c2) swap seeded at conflicting vertex v!
    // Evaluates exact delta_F of flipping c1 <-> c2 on the (c1, c2)-component of v.
    int try_kempe_swap(int v, XorShift64& rng, int max_delta_accept, int& swaps_done) {
        int c1 = col[v];
        int best_c2 = -1;
        int best_delta = max_delta_accept + 1;
        int tries = std::min(K - 1, 10);

        for (int t = 0; t < tries; ++t) {
            int c2 = rng.next_int(K - 1);
            if (c2 >= c1) ++c2;
            // Extract connected component in (c1, c2)-subgraph starting from v
            ++k_stamp;
            k_queue.clear();
            k_mark[v] = k_stamp;
            k_queue.push_back(v);
            size_t head = 0;
            bool aborted = false;
            while (head < k_queue.size()) {
                int u = k_queue[head++];
                int cu = col[u];
                int other_c = (cu == c1) ? c2 : c1;
                for (int w : g.adj[u]) {
                    if (col[w] == other_c && k_mark[w] != k_stamp) {
                        k_mark[w] = k_stamp;
                        k_queue.push_back(w);
                        if (k_queue.size() > static_cast<size_t>(g.N / 2 + 4)) {
                            aborted = true;
                            break;
                        }
                    }
                }
                if (aborted) break;
            }
            if (aborted || k_queue.size() <= 1) continue;

            // Compute exact delta_F of swapping c1 <-> c2 across k_queue
            // Note: edges BETWEEN vertices of same color inside k_queue stay monochromatic;
            // edges between c1 and c2 inside k_queue stay bichromatic!
            // ONLY edges from u in k_queue to w NOT in k_queue change conflict status!
            int delta = 0;
            for (int u : k_queue) {
                int cu = col[u];
                int new_cu = (cu == c1) ? c2 : c1;
                for (int w : g.adj[u]) {
                    if (k_mark[w] == k_stamp) continue;
                    int cw = col[w];
                    if (cw == cu) --delta;
                    else if (cw == new_cu) ++delta;
                }
            }
            if (delta < best_delta) {
                best_delta = delta;
                best_c2 = c2;
                if (delta < 0) break;
            }
        }

        if (best_c2 != -1 && best_delta <= max_delta_accept) {
            // Re-extract chosen Kempe component and apply moves cleanly
            ++k_stamp;
            k_queue.clear();
            k_mark[v] = k_stamp;
            k_queue.push_back(v);
            size_t head = 0;
            while (head < k_queue.size()) {
                int u = k_queue[head++];
                int other_c = (col[u] == c1) ? best_c2 : c1;
                for (int w : g.adj[u]) {
                    if (col[w] == other_c && k_mark[w] != k_stamp) {
                        k_mark[w] = k_stamp;
                        k_queue.push_back(w);
                    }
                }
            }
            for (int u : k_queue) {
                apply_move(u, (col[u] == c1) ? best_c2 : c1);
            }
            ++swaps_done;
            return best_delta;
        }
        return 0;
    }

    // Run Adaptive TabuCol (optionally enhanced with Kempe-Chain + Dynamic Frequency Perturbation)
    int run_tabu(
        int max_iters,
        bool enable_prism_enhancements,
        XorShift64& rng,
        Clock::time_point t0,
        double time_limit,
        const std::atomic<int>* global_best_k,
        int target_k,
        std::vector<int>& best_col,
        int& out_iters,
        int& out_kempe_swaps) {
        int best_F = F;
        best_col = col;
        int stall = 0;
        int pert_mode_left = 0;
        const int kempe_period = (g.N >= 800) ? 3000 : 4000;
        const int pert_period = (g.N >= 800) ? 9000 : 12000;

        for (int iter = 1; iter <= max_iters; ++iter) {
            if (F == 0) {
                best_F = 0;
                best_col = col;
                out_iters += iter;
                return 0;
            }
            if ((iter & 255) == 0) {
                if (elapsed_sec(t0) >= time_limit) {
                    out_iters += iter;
                    return best_F;
                }
                if (global_best_k != nullptr && global_best_k->load(std::memory_order_relaxed) <= target_k) {
                    out_iters += iter;
                    return best_F;
                }
            }

            if (enable_prism_enhancements && (iter & 31) == 0) {
                for (int v : conf_list) ++freq[v];
            }

            int best_v = -1;
            int best_c = -1;
            int best_delta = std::numeric_limits<int>::max();
            int best_tie_score = std::numeric_limits<int>::min();
            int tie_cnt = 0;

            int best_tabu_v = -1;
            int best_tabu_c = -1;
            int best_tabu_delta = std::numeric_limits<int>::max();
            int tabu_tie_cnt = 0;

            const bool use_freq_bias = (pert_mode_left > 0);
            if (pert_mode_left > 0) --pert_mode_left;

            for (int v : conf_list) {
                const int old_c = col[v];
                const size_t base = static_cast<size_t>(v) * K;
                const int cur_g = gamma[base + old_c];
                const int fv = use_freq_bias ? freq[v] : 0;

                const int32_t* g_row = gamma.data() + base;
                const int* t_row = tabu_until.data() + base;
                for (int c = 0; c < K; ++c) {
                    if (c == old_c) continue;
                    int delta = g_row[c] - cur_g;
                    if (delta > best_delta && delta > best_tabu_delta) continue;
                    bool is_tabu = (t_row[c] > iter);
                    bool aspired = (F + delta < best_F);

                    if (!is_tabu || aspired) {
                        if (delta < best_delta) {
                            best_delta = delta;
                            best_v = v;
                            best_c = c;
                            best_tie_score = fv;
                            tie_cnt = 1;
                        } else if (delta == best_delta) {
                            if (use_freq_bias && fv > best_tie_score) {
                                best_v = v;
                                best_c = c;
                                best_tie_score = fv;
                                tie_cnt = 1;
                            } else if (!use_freq_bias || fv == best_tie_score) {
                                ++tie_cnt;
                                if (rng.next_int(tie_cnt) == 0) {
                                    best_v = v;
                                    best_c = c;
                                }
                            }
                        }
                    } else {
                        if (delta < best_tabu_delta) {
                            best_tabu_delta = delta;
                            best_tabu_v = v;
                            best_tabu_c = c;
                            tabu_tie_cnt = 1;
                        } else if (delta == best_tabu_delta) {
                            ++tabu_tie_cnt;
                            if (rng.next_int(tabu_tie_cnt) == 0) {
                                best_tabu_v = v;
                                best_tabu_c = c;
                            }
                        }
                    }
                }
            }

            if (best_v == -1) {
                best_v = best_tabu_v;
                best_c = best_tabu_c;
            }
            if (best_v == -1) break;

            int old_c = col[best_v];
            int tenure = rng.next_int(10) + static_cast<int>(0.6 * static_cast<double>(F));
            tabu_until[static_cast<size_t>(best_v) * K + old_c] = iter + std::max(1, tenure);
            apply_move(best_v, best_c);

            if (F < best_F) {
                best_F = F;
                best_col = col;
                stall = 0;
                if (best_F == 0) {
                    out_iters += iter;
                    return 0;
                }
            } else {
                ++stall;
                if (enable_prism_enhancements && !conf_list.empty()) {
                    if (stall > 0 && (stall % kempe_period) == 0) {
                        // Zero-degradation exact Kempe-Chain plateau jump (delta <= 0 strictly!)
                        int kv = conf_list[rng.next_int(static_cast<int>(conf_list.size()))];
                        for (int sample = 0; sample < 4; ++sample) {
                            int cand = conf_list[rng.next_int(static_cast<int>(conf_list.size()))];
                            if (freq[cand] > freq[kv]) kv = cand;
                        }
                        try_kempe_swap(kv, rng, 0, out_kempe_swaps);
                        if (F < best_F) {
                            best_F = F;
                            best_col = col;
                            stall = 0;
                            if (best_F == 0) {
                                out_iters += iter;
                                return 0;
                            }
                        }
                    }
                    if (stall > 0 && (stall % pert_period) == 0) {
                        // Non-destructive Dynamic Conflict-Frequency tie-break bias phase
                        pert_mode_left = 500;
                        for (int& fv : freq) fv >>= 1;
                    }
                }
            }
        }
        out_iters += max_iters;
        return best_F;
    }
};

// ============================================================================
// GPX2 Crossover (Greedy Partition Crossover with Conflict Tie-Break)
// ============================================================================
static std::vector<int> gpx2_crossover(
    const Graph& g,
    const std::vector<int>& p1,
    const std::vector<int>& p2,
    int K,
    XorShift64& rng) {
    const int N = g.N;
    std::vector<int> child(N, -1);

    std::vector<std::vector<int>> cls[2];
    cls[0].assign(K, {});
    cls[1].assign(K, {});
    for (int v = 0; v < N; ++v) {
        cls[0][p1[v]].push_back(v);
        cls[1][p2[v]].push_back(v);
    }
    std::vector<int> rem_cnt[2];
    rem_cnt[0].resize(K);
    rem_cnt[1].resize(K);
    for (int c = 0; c < K; ++c) {
        rem_cnt[0][c] = static_cast<int>(cls[0][c].size());
        rem_cnt[1][c] = static_cast<int>(cls[1][c].size());
    }

    int start_turn = rng.next_int(2);
    for (int c = 0; c < K; ++c) {
        int par = (start_turn + c) & 1;
        int best_cls = -1;
        int best_sz = -1;
        int ties = 0;
        for (int pc = 0; pc < K; ++pc) {
            int sz = rem_cnt[par][pc];
            if (sz > best_sz) {
                best_sz = sz;
                best_cls = pc;
                ties = 1;
            } else if (sz == best_sz && sz > 0) {
                ++ties;
                if (rng.next_int(ties) == 0) best_cls = pc;
            }
        }
        if (best_cls == -1 || best_sz <= 0) continue;
        for (int v : cls[par][best_cls]) {
            if (child[v] == -1) {
                child[v] = c;
                --rem_cnt[0][p1[v]];
                --rem_cnt[1][p2[v]];
            }
        }
    }

    // Assign any remaining unassigned vertices to minimum-conflict color
    std::vector<int> c_hits(K, 0);
    for (int v = 0; v < N; ++v) {
        if (child[v] != -1) continue;
        std::fill(c_hits.begin(), c_hits.end(), 0);
        for (int u : g.adj[v]) {
            if (child[u] != -1) ++c_hits[child[u]];
        }
        int best_c = 0;
        int best_h = c_hits[0];
        int ties = 1;
        for (int c = 1; c < K; ++c) {
            if (c_hits[c] < best_h) {
                best_h = c_hits[c];
                best_c = c;
                ties = 1;
            } else if (c_hits[c] == best_h) {
                ++ties;
                if (rng.next_int(ties) == 0) best_c = c;
            }
        }
        child[v] = best_c;
    }
    return child;
}

// Drop a valid (K+1)-coloring down to a low-conflict K-coloring by eliminating
// the smallest color class and reassigning its vertices greedily to min-conflict colors.
static std::vector<int> reduce_coloring_by_one(const Graph& g, const std::vector<int>& valid_col, int new_K, XorShift64& rng) {
    const int old_K = new_K + 1;
    std::vector<int> counts(old_K, 0);
    for (int c : valid_col) ++counts[c];
    int drop_c = 0;
    for (int c = 1; c < old_K; ++c) {
        if (counts[c] < counts[drop_c]) drop_c = c;
    }
    std::vector<int> out(g.N, -1);
    std::vector<int> displaced;
    for (int v = 0; v < g.N; ++v) {
        int c = valid_col[v];
        if (c == drop_c) {
            displaced.push_back(v);
        } else {
            out[v] = (c > drop_c) ? (c - 1) : c;
        }
    }
    std::vector<int> hits(new_K, 0);
    for (int v : displaced) {
        std::fill(hits.begin(), hits.end(), 0);
        for (int u : g.adj[v]) {
            if (out[u] != -1) ++hits[out[u]];
        }
        int best_c = 0, best_h = hits[0], ties = 1;
        for (int c = 1; c < new_K; ++c) {
            if (hits[c] < best_h) {
                best_h = hits[c];
                best_c = c;
                ties = 1;
            } else if (hits[c] == best_h) {
                ++ties;
                if (rng.next_int(ties) == 0) best_c = c;
            }
        }
        out[v] = best_c;
    }
    return out;
}

// Fast partition diversity check: fraction of edges/pairs differing between two K-colorings
static double approx_partition_diff(const std::vector<int>& a, const std::vector<int>& b, XorShift64& rng) {
    const int N = static_cast<int>(a.size());
    int diff = 0;
    const int samples = 200;
    for (int i = 0; i < samples; ++i) {
        int u = rng.next_int(N);
        int v = rng.next_int(N);
        bool sa = (a[u] == a[v]);
        bool sb = (b[u] == b[v]);
        if (sa != sb) ++diff;
    }
    return static_cast<double>(diff) / samples;
}

struct IslandResult {
    int init_k = std::numeric_limits<int>::max();
    int best_k = std::numeric_limits<int>::max();
    std::vector<int> best_col;
    int tabu_iters = 0;
    int gpx_gens = 0;
    int kempe_swaps = 0;
    int restarts = 0;
    double elapsed_s = 0.0;
};

static IslandResult run_island(
    const Graph& g,
    const std::string& mode,
    double time_limit,
    uint64_t seed,
    int worker_id,
    std::atomic<int>& global_best_k,
    std::vector<int>& global_best_col,
    std::mutex& global_mtx) {
    IslandResult res;
    auto t0 = Clock::now();
    XorShift64 rng(seed);

    auto publish_best = [&](int k, const std::vector<int>& col) {
        if (k < res.best_k) {
            res.best_k = k;
            res.best_col = col;
        }
        if (k < global_best_k.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(global_mtx);
            if (k < global_best_k.load(std::memory_order_relaxed)) {
                global_best_col = col;
                global_best_k.store(k, std::memory_order_relaxed);
            }
        }
    };

    // ------------------------------------------------------------------------
    // Mode 1: Multi-Start DSATUR
    // ------------------------------------------------------------------------
    if (mode == "dsatur") {
        std::vector<int> col;
        int max_r = (g.N >= 1000) ? 40 : 256;
        for (int r = 0; r < max_r && elapsed_sec(t0) < time_limit; ++r) {
            int k = run_dsatur_once(g, rng, (r == 0 && worker_id == 0), col);
            if (r == 0) res.init_k = k;
            publish_best(k, col);
            ++res.restarts;
        }
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    // ------------------------------------------------------------------------
    // Mode 2: Multi-Start RLF
    // ------------------------------------------------------------------------
    if (mode == "rlf") {
        std::vector<int> col;
        int max_r = (g.N >= 1000) ? 25 : 180;
        for (int r = 0; r < max_r && elapsed_sec(t0) < time_limit; ++r) {
            int k = run_rlf_once(g, rng, (r == 0 && worker_id == 0), col);
            if (r == 0) res.init_k = k;
            publish_best(k, col);
            ++res.restarts;
        }
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    // ------------------------------------------------------------------------
    // Shared Fast Initial Upper Bound for tabucol and bw_color_prism
    // ------------------------------------------------------------------------
    {
        std::vector<int> c1, c2;
        int k1 = run_dsatur_once(g, rng, (worker_id == 0), c1);
        res.init_k = k1;
        publish_best(k1, c1);
        if (elapsed_sec(t0) < time_limit * 0.25) {
            int k2 = run_rlf_once(g, rng, (worker_id == 0), c2);
            if (k2 < res.init_k) res.init_k = k2;
            publish_best(k2, c2);
        }
        if (mode == "bw_color_prism" && elapsed_sec(t0) < time_limit * 0.20) {
            // Stochastic Conflict-Degree MIS Peeling (2 fast trials on large graphs)
            int mis_trials = (g.N >= 500) ? 2 : 3;
            for (int t = 0; t < mis_trials && elapsed_sec(t0) < time_limit * 0.20; ++t) {
                std::vector<int> cm;
                int km = run_mis_peeling_once(g, rng, cm);
                if (km < res.init_k) res.init_k = km;
                publish_best(km, cm);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Mode 3: Pure Multi-Start Adaptive TabuCol
    // ------------------------------------------------------------------------
    if (mode == "tabucol") {
        const int tabu_burst = (g.N >= 900) ? 60000 : 120000;
        while (elapsed_sec(t0) < time_limit) {
            int cur_best = global_best_k.load(std::memory_order_relaxed);
            if (cur_best <= 2) break;
            int target_k = cur_best - 1;
            std::vector<int> base_col;
            {
                std::lock_guard<std::mutex> lk(global_mtx);
                base_col = global_best_col;
                cur_best = global_best_k.load(std::memory_order_relaxed);
            }
            target_k = cur_best - 1;
            if (target_k < 2) break;

            TabuState ts(g, target_k);
            bool solved = false;
            int attempt = 0;
            while (elapsed_sec(t0) < time_limit &&
                   global_best_k.load(std::memory_order_relaxed) > target_k) {
                std::vector<int> start_col;
                if (attempt == 0) {
                    start_col = reduce_coloring_by_one(g, base_col, target_k, rng);
                } else {
                    start_col.resize(g.N);
                    for (int v = 0; v < g.N; ++v) start_col[v] = rng.next_int(target_k);
                }
                ts.init_from(start_col);
                std::vector<int> cand;
                int f_best = ts.run_tabu(
                    tabu_burst, false, rng, t0, time_limit, &global_best_k, target_k,
                    cand, res.tabu_iters, res.kempe_swaps);
                ++res.restarts;
                ++attempt;
                if (f_best == 0) {
                    int actual_k = 0;
                    if (verify_and_normalize(g, cand, actual_k)) {
                        publish_best(actual_k, cand);
                        solved = true;
                        break;
                    }
                }
            }
            if (!solved && elapsed_sec(t0) >= time_limit) break;
        }
        res.elapsed_s = elapsed_sec(t0);
        return res;
    }

    // ------------------------------------------------------------------------
    // Mode 4: BW-COLOR-PRISM (HEAD-Style Dual-Parent GPX2 + Elite Archive +
    //         Exact Kempe-Chain Plateau Jump + Dynamic Freq-Biased TabuCol)
    // ------------------------------------------------------------------------
    const int tabu_gen_iters = (g.N >= 900) ? 14000 : ((g.N >= 400) ? 12000 : 10000);

    while (elapsed_sec(t0) < time_limit) {
        std::vector<int> base_col;
        int cur_best = 0;
        {
            std::lock_guard<std::mutex> lk(global_mtx);
            base_col = global_best_col;
            cur_best = global_best_k.load(std::memory_order_relaxed);
        }
        int target_k = cur_best - 1;
        if (target_k < 2) break;

        TabuState ts(g, target_k);
        bool solved = false;

        // Fast 2-parent HEAD initialization: p1 from reduced best_col, p2 from fresh random K-coloring
        std::vector<int> p1, p2, elite1, elite2;
        int f1 = std::numeric_limits<int>::max();
        int f2 = std::numeric_limits<int>::max();
        int fe1 = std::numeric_limits<int>::max();
        int fe2 = std::numeric_limits<int>::max();

        auto repair_and_check = [&](const std::vector<int>& init_c, int iters, std::vector<int>& out_c, int& out_f) -> bool {
            ts.init_from(init_c);
            out_f = ts.run_tabu(
                iters, true, rng, t0, time_limit, &global_best_k, target_k,
                out_c, res.tabu_iters, res.kempe_swaps);
            if (out_f == 0) {
                int actual_k = 0;
                if (verify_and_normalize(g, out_c, actual_k)) {
                    publish_best(actual_k, out_c);
                    return true;
                }
            }
            return false;
        };

        // Init p1 (warm reduced with 2.5x TabuCol burst so fast K->K-1 drops finish immediately)
        {
            std::vector<int> s1 = reduce_coloring_by_one(g, base_col, target_k, rng);
            ++res.restarts;
            if (repair_and_check(s1, (tabu_gen_iters * 5) / 2, p1, f1)) continue;
            elite1 = p1;
            fe1 = f1;
        }
        if (elapsed_sec(t0) >= time_limit || global_best_k.load(std::memory_order_relaxed) <= target_k) continue;

        // Init p2 (fresh randomized DSATUR-truncated K-coloring for strong yet diverse basin!)
        auto make_diverse_seed = [&]() -> std::vector<int> {
            std::vector<int> dcol;
            int dk = run_dsatur_once(g, rng, false, dcol);
            if (dk <= target_k) return dcol;
            // Fold colors >= target_k into minimum-conflict colors in 0..target_k-1
            std::vector<int> hits(target_k, 0);
            for (int v = 0; v < g.N; ++v) {
                if (dcol[v] >= target_k) dcol[v] = -1;
            }
            for (int v = 0; v < g.N; ++v) {
                if (dcol[v] != -1) continue;
                std::fill(hits.begin(), hits.end(), 0);
                for (int u : g.adj[v]) if (dcol[u] != -1) ++hits[dcol[u]];
                int bc = 0, bh = hits[0], ties = 1;
                for (int c = 1; c < target_k; ++c) {
                    if (hits[c] < bh) { bh = hits[c]; bc = c; ties = 1; }
                    else if (hits[c] == bh && rng.next_int(++ties) == 0) bc = c;
                }
                dcol[v] = bc;
            }
            return dcol;
        };

        {
            std::vector<int> s2 = make_diverse_seed();
            ++res.restarts;
            if (repair_and_check(s2, (tabu_gen_iters * 3) / 2, p2, f2)) continue;
            elite2 = p2;
            fe2 = f2;
        }

        // HEAD Dual-Parent Evolutionary GPX2 Loop (cycles of 10 gens + elite diversity refresh!)
        int cycle_gen = 0;
        int total_gen = 0;
        while (elapsed_sec(t0) < time_limit &&
               global_best_k.load(std::memory_order_relaxed) > target_k) {
            std::vector<int> c1_raw = gpx2_crossover(g, p1, p2, target_k, rng);
            std::vector<int> c2_raw = gpx2_crossover(g, p2, p1, target_k, rng);

            // Adaptive intensification: deepen TabuCol when near 0-conflict or late generations
            int depth_mult = (std::min(f1, f2) <= 5 || total_gen >= 18) ? 2 : 1;
            int cur_iters = tabu_gen_iters * depth_mult;

            std::vector<int> c1, c2;
            int fc1 = 0, fc2 = 0;
            ++res.gpx_gens;
            if (repair_and_check(c1_raw, cur_iters, c1, fc1)) {
                solved = true;
                break;
            }
            if (elapsed_sec(t0) >= time_limit || global_best_k.load(std::memory_order_relaxed) <= target_k) break;

            ++res.gpx_gens;
            if (repair_and_check(c2_raw, cur_iters, c2, fc2)) {
                solved = true;
                break;
            }

            p1 = std::move(c1);
            f1 = fc1;
            p2 = std::move(c2);
            f2 = fc2;

            if (f1 < fe1) { elite1 = p1; fe1 = f1; }
            if (f2 < fe1) { elite1 = p2; fe1 = f2; }

            ++cycle_gen;
            ++total_gen;

            // Every 10 generations (or if p1 & p2 converged), inject HEAD elite archive / fresh diversity!
            bool too_close = (approx_partition_diff(p1, p2, rng) < 0.02);
            if (cycle_gen >= 10 || too_close) {
                if (fe1 < fe2) {
                    elite2 = elite1;
                    fe2 = fe1;
                }
                if (too_close || (total_gen % 20 == 0)) {
                    // Inject one fresh diversified individual against elite2 for macro-basin exploration
                    p1 = elite2;
                    f1 = fe2;
                    std::vector<int> fresh = make_diverse_seed();
                    ++res.restarts;
                    if (repair_and_check(fresh, tabu_gen_iters, p2, f2)) {
                        solved = true;
                        break;
                    }
                } else {
                    // Swap elite2 back in as p1 while keeping best current as p2
                    if (f1 < f2) {
                        p2 = p1;
                        f2 = f1;
                    }
                    p1 = elite2;
                    f1 = fe2;
                }
                elite1 = p1;
                fe1 = f1;
                cycle_gen = 0;
            }
        }
        if (!solved && elapsed_sec(t0) >= time_limit) break;
    }

    res.elapsed_s = elapsed_sec(t0);
    return res;
}

bool write_sol_file(const Graph& g, const std::vector<int>& col, int k, const std::string& path) {
    std::ofstream out(path);
    if (!out) return false;
    out << "c BW-COLOR-PRISM verified coloring K=" << k << " N=" << g.N << " E=" << g.M << "\n";
    for (int i = 0; i < g.N; ++i) {
        out << col[i] << "\n";
    }
    return true;
}

} // namespace gcol

int main(int argc, char** argv) {
    std::string col_path;
    std::string out_sol;
    std::string mode = "bw_color_prism";
    double time_limit = 5.0;
    int threads = 1;
    uint64_t seed = 42;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--col" && i + 1 < argc) col_path = argv[++i];
        else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--time" && i + 1 < argc) time_limit = std::stod(argv[++i]);
        else if (arg == "--threads" && i + 1 < argc) threads = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
        else if (arg == "--out-sol" && i + 1 < argc) out_sol = argv[++i];
        else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 2;
        }
    }

    if (col_path.empty()) {
        std::cerr << "Usage: bw_color_prism --col <file.col> --mode <dsatur|rlf|tabucol|bw_color_prism> "
                  << "--time <sec> [--threads <n>] [--seed <s>] [--out-sol <file.col.sol>]\n";
        return 2;
    }

    auto t_total = gcol::Clock::now();
    gcol::Graph g;
    if (!g.load_dimacs(col_path)) {
        std::cerr << "Failed to load DIMACS graph: " << col_path << "\n";
        return 3;
    }

    std::atomic<int> global_best_k(std::numeric_limits<int>::max());
    std::vector<int> global_best_col;
    std::mutex global_mtx;

    std::vector<gcol::IslandResult> results(threads);
    if (threads == 1) {
        results[0] = gcol::run_island(g, mode, time_limit, seed, 0, global_best_k, global_best_col, global_mtx);
    } else {
#ifdef _OPENMP
        omp_set_num_threads(threads);
#pragma omp parallel for schedule(static, 1)
#endif
        for (int w = 0; w < threads; ++w) {
            uint64_t w_seed = seed + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(w + 1);
            results[w] = gcol::run_island(g, mode, time_limit, w_seed, w, global_best_k, global_best_col, global_mtx);
        }
    }

    int init_k = std::numeric_limits<int>::max();
    int64_t sum_tabu = 0, sum_gpx = 0, sum_kempe = 0, sum_restarts = 0;
    for (int w = 0; w < threads; ++w) {
        if (results[w].init_k < init_k) init_k = results[w].init_k;
        sum_tabu += results[w].tabu_iters;
        sum_gpx += results[w].gpx_gens;
        sum_kempe += results[w].kempe_swaps;
        sum_restarts += results[w].restarts;
    }

    int verified_k = 0;
    if (!gcol::verify_and_normalize(g, global_best_col, verified_k)) {
        std::cerr << "INTERNAL VERIFICATION FAILURE: monochromatic edge or invalid coloring!\n";
        return 9;
    }

    if (!out_sol.empty()) {
        if (!gcol::write_sol_file(g, global_best_col, verified_k, out_sol)) {
            std::cerr << "Failed to write solution file: " << out_sol << "\n";
            return 6;
        }
    }

    double total_s = gcol::elapsed_sec(t_total);
    std::cout << std::fixed << std::setprecision(4)
              << "{"
              << "\"mode\":\"" << mode << "\","
              << "\"vertices\":" << g.N << ","
              << "\"edges\":" << g.M << ","
              << "\"threads\":" << threads << ","
              << "\"seed\":" << seed << ","
              << "\"init_k\":" << init_k << ","
              << "\"k\":" << verified_k << ","
              << "\"tabu_iters\":" << sum_tabu << ","
              << "\"gpx_gens\":" << sum_gpx << ","
              << "\"kempe_swaps\":" << sum_kempe << ","
              << "\"restarts\":" << sum_restarts << ","
              << "\"total_s\":" << total_s
              << "}\n";
    return 0;
}
