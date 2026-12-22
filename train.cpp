#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "board_cfg.h"
#include "ntuple.h"
#include "search.h"

struct BestMove {
    int      dir    = -1;
    uint32_t reward = 0;
    Board    after  = 0;
    float    value  = 0.0f;
};

static int g_dg = 0;
static Board dg(Board b) { return g_dg ? downgrade(b, g_dg) : b; }

static BestMove greedy(const ntuple::Network& net, Board b) {
    BestMove best;
    float best_value = -1e30f;
    for (int dir = 0; dir < 4; ++dir) {
        MoveOut m = apply_move(dir, b);
        if (!m.moved) continue;
        float v = float(m.reward) + net.value(dg(m.board));
        if (v > best_value) {
            best_value = v;
            best = {dir, m.reward, m.board, v};
        }
    }
    return best;
}

static BestMove random_move(Board b, uint64_t r) {
    BestMove ms[4];
    int n = 0;
    for (int dir = 0; dir < 4; ++dir) {
        MoveOut m = apply_move(dir, b);
        if (m.moved) ms[n++] = {dir, m.reward, m.board, 0.0f};
    }
    return n ? ms[r % n] : BestMove{};
}

struct Stats {
    std::atomic<uint64_t> games{0};
    std::atomic<uint64_t> score_sum{0};
    std::atomic<uint64_t> moves_sum{0};
    static constexpr int MAX_EXP_BUCKETS = 18;
    std::atomic<uint64_t> reached[MAX_EXP_BUCKETS];
    Stats() { for (auto& r : reached) r.store(0); }

    void record(uint64_t score, int moves, int max_e) {
        games.fetch_add(1, std::memory_order_relaxed);
        score_sum.fetch_add(score, std::memory_order_relaxed);
        moves_sum.fetch_add(uint64_t(moves), std::memory_order_relaxed);
        if (max_e < MAX_EXP_BUCKETS) reached[max_e].fetch_add(1, std::memory_order_relaxed);
    }
};

struct Window {
    uint64_t games = 0, score = 0, moves = 0, reached[Stats::MAX_EXP_BUCKETS] = {0};
};

static constexpr double MAX_SANE_WEIGHT = 1e7;

static constexpr double HARD_DIVERGENCE = 1e12;

// catches a diverging run before it overwrites a good file
static bool weights_sane(const ntuple::Network& net, double* worst = nullptr,
                         size_t stride = 1, uint64_t* over = nullptr) {
    double mx = 0.0;
    uint64_t insane = 0, seen = 0;
    for (int s = 0; s < ntuple::N_STAGES; ++s) {
        const float* base = &net.w[size_t(s) * ntuple::STAGE_SIZE];
        for (size_t i = 0; i < ntuple::STAGE_SIZE; i += stride) {
            float v = base[i];
            if (!std::isfinite(v)) { if (worst) *worst = INFINITY; if (over) *over = 1; return false; }
            double a = std::fabs(double(v));
            if (a > mx) mx = a;
            if (a > MAX_SANE_WEIGHT) ++insane;
            ++seen;
        }
    }
    if (worst) *worst = mx;
    if (over) *over = insane;
    (void)seen;
    return mx <= MAX_SANE_WEIGHT;
}

static uint64_t stage_hash(const ntuple::Network& net, int s) {
    const float* base = &net.w[size_t(s) * ntuple::STAGE_SIZE];
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < ntuple::STAGE_SIZE; ++i) {
        uint32_t bits;
        std::memcpy(&bits, &base[i], sizeof(bits));
        h = (h ^ bits) * 0x100000001b3ULL;
    }
    return h;
}

static Window snapshot(const Stats& s) {
    Window w;
    w.games = s.games.load();
    w.score = s.score_sum.load();
    w.moves = s.moves_sum.load();
    for (int i = 0; i < Stats::MAX_EXP_BUCKETS; ++i) w.reached[i] = s.reached[i].load();
    return w;
}

int main(int argc, char* argv[]) {
    init_tables();

    uint64_t total_games = 20000;
    float    alpha       = -1.0f;
    bool     use_tc      = true;
    float    tc_decay    = 0.999f;
    double   max_seconds = 0.0;
    float    terminal_penalty = 0.0f;
    uint64_t cli_seed    = 0;
    bool     have_seed   = false;
    int      threads     = 1;
    uint64_t report_every = 1000;
    uint64_t save_every   = 5000;
    double   min_save_seconds = 300.0;
    std::string out_path  = "ntuple.bin";
    std::string tc_hist_path;
    std::string resume_path;
    bool tc_state = true;
    bool tc_state_every_save = false;
    double tc_save_seconds = 0.0;
    double tc_warmup_seconds = 0.0;
    float    l2 = 0.0f;
    bool     l2_center = false;
    float    wd = 0.0f;
    double   gwd = 0.0;
    float    wclip = 0.0f;
    bool     sround = false;
    float    restart_p = 0.0f;
    int      restart_stage = 4;
    std::string restart_file;
    std::string replay_file;
    int      replay_passes = 1;
    int      search_depth = 0;
    float    lambda = 0.0f;
    int      lambda_len = 10;
    float    eps = 0.0f;
    int      act_dg = 0;
    float    alpha_final = -1.0f;
    double   anneal_hours = 0.0;
    int      train_stage = -1;

    for (int i = 1; i < argc; ++i) {
        auto arg = [&](const char* name) { return std::strcmp(argv[i], name) == 0; };
        if      (arg("--games")   && i + 1 < argc) total_games  = std::strtoull(argv[++i], nullptr, 10);
        else if (arg("--alpha")   && i + 1 < argc) alpha        = float(std::atof(argv[++i]));
        else if (arg("--threads") && i + 1 < argc) threads      = std::atoi(argv[++i]);
        else if (arg("--out")     && i + 1 < argc) out_path     = argv[++i];
        else if (arg("--resume")  && i + 1 < argc) resume_path  = argv[++i];
        else if (arg("--report")  && i + 1 < argc) report_every = std::strtoull(argv[++i], nullptr, 10);
        else if (arg("--save-every") && i + 1 < argc) save_every = std::strtoull(argv[++i], nullptr, 10);
        else if (arg("--seed")    && i + 1 < argc) { cli_seed = std::strtoull(argv[++i], nullptr, 10); have_seed = true; }
        else if (arg("--no-tc"))  use_tc = false;
        else if (arg("--tc-decay") && i + 1 < argc) tc_decay = float(std::atof(argv[++i]));
        else if (arg("--max-seconds") && i + 1 < argc) max_seconds = std::atof(argv[++i]);
        else if (arg("--terminal-penalty") && i + 1 < argc) terminal_penalty = float(std::atof(argv[++i]));
        else if (arg("--min-save-seconds") && i + 1 < argc) min_save_seconds = std::atof(argv[++i]);
        else if (arg("--tc-hist") && i + 1 < argc) tc_hist_path = argv[++i];
        else if (arg("--no-tc-state")) tc_state = false;
        else if (arg("--tc-state-every-save")) tc_state_every_save = true;
        else if (arg("--tc-save-seconds") && i + 1 < argc) tc_save_seconds = std::atof(argv[++i]);
        else if (arg("--tc-warmup-seconds") && i + 1 < argc) tc_warmup_seconds = std::atof(argv[++i]);
        else if (arg("--l2") && i + 1 < argc) l2 = float(std::atof(argv[++i]));
        else if (arg("--l2-center")) l2_center = true;
        else if (arg("--wd") && i + 1 < argc) wd = float(std::atof(argv[++i]));
        else if (arg("--gwd") && i + 1 < argc) gwd = std::atof(argv[++i]);
        else if (arg("--wclip") && i + 1 < argc) wclip = float(std::atof(argv[++i]));
        else if (arg("--sround")) sround = true;
        else if (arg("--restart") && i + 1 < argc) restart_p = float(std::atof(argv[++i]));
        else if (arg("--restart-stage") && i + 1 < argc) restart_stage = std::atoi(argv[++i]);
        else if (arg("--restart-file") && i + 1 < argc) restart_file = argv[++i];
        else if (arg("--replay") && i + 1 < argc) {
            std::string v = argv[++i]; size_t c = v.rfind(':');
            if (c != std::string::npos) { replay_passes = std::atoi(v.c_str() + c + 1); v.resize(c); }
            replay_file = v;
        }
        else if (arg("--lambda") && i + 1 < argc) lambda = float(std::atof(argv[++i]));
        else if (arg("--lambda-len") && i + 1 < argc) lambda_len = std::max(1, std::atoi(argv[++i]));
        else if (arg("--eps") && i + 1 < argc) eps = float(std::atof(argv[++i]));
        else if (arg("--act-downgrade") && i + 1 < argc) act_dg = std::atoi(argv[++i]);
        else if (arg("--train-dg") && i + 1 < argc) g_dg = std::atoi(argv[++i]);
        else if (arg("--search-depth") && i + 1 < argc) search_depth = std::atoi(argv[++i]);
        else if (arg("--alpha-final") && i + 1 < argc) alpha_final = float(std::atof(argv[++i]));
        else if (arg("--anneal-hours") && i + 1 < argc) anneal_hours = std::atof(argv[++i]);
        else if (arg("--train-stage") && i + 1 < argc) train_stage = std::atoi(argv[++i]);
        else if (arg("--help") || arg("-h")) {
            std::printf(
                "usage: %s [options]\n"
                "  --games N        self-play games to run (default 20000)\n"
                "  --alpha F        TD learning rate (default scales as 1/sqrt(threads))\n"
                "  --no-tc          disable temporal-coherence adaptive step sizes\n"
                "  --threads N      parallel self-play workers (default 1)\n"
                "  --out FILE       weights output (default ntuple.bin)\n"
                "  --resume FILE    continue training from existing weights\n"
                "  --report N       print progress every N games (default 1000)\n"
                "  --save-every N   checkpoint every N games (default 5000)\n"
                "  --max-seconds F  stop and save after F seconds of wall clock\n"
                "  --terminal-penalty F  value a dead position at -F instead of 0 (default 0)\n"
                "  --min-save-seconds F  never checkpoint more often than this (default 300)\n"
                "  --seed N         seed all workers reproducibly\n"
                "  --tc-hist FILE   on exit, write the histogram of temporal-coherence\n"
                "                   step ratios |net|/|abs| (256 bins over [0,1])\n"
                "  --no-tc-state    do not load or save the FILE.tc accumulator sidecar\n"
                "  --tc-state-every-save  write the sidecar at every checkpoint, not just\n"
                "                   the last one (2x the weight file each time)\n"
                "  --tc-save-seconds F  write the sidecar with a checkpoint at most every F seconds\n"
                "  --tc-warmup-seconds F  on a resume without a sidecar, play F seconds with the\n"
                "                   weights frozen so the accumulators fill first\n"
                "  --l2 F           pull each updated weight toward 0 by alpha*F*w (default 0)\n"
                "  --l2-center      pull toward the mean of the board's active weights instead,\n"
                "                   so the board's value is unchanged by the pull\n"
                "  --wd F           shrink each visited weight by F*w per visit, outside TC\n"
                "  --gwd F          shrink every weight (just the --train-stage one) by F per hour, at saves\n"
                "  --wclip F        keep every trained weight within [-F, F] (TC only)\n"
                "  --sround         round weight updates stochastically, so small steps survive\n"
                "  --restart P      start a share P of games from a board this worker saw at\n"
                "                   --restart-stage K or later (default 4); only fresh games\n"
                "                   go into the reported mean\n"
                "  --restart-file F draw restarts from boards in F (solver --dump) instead\n"
                "  --replay F:N     N TD passes over solver --dump-traj games (every move), then save\n"
                "  --lambda L       TD(L) targets over the last --lambda-len N afterstates\n"
                "                   (default 10), updated N moves late\n"
                "  --eps P          play a random move with probability P (target stays greedy)\n"
                "  --act-downgrade E  once the largest tile is 2^E, pick moves as solver --downgrade\n"
                "                   does; the update and target stay on the real board\n"
                "  --train-dg E     value and train on afterstates downgraded at 2^E (solver --downgrade-leaf)\n"
                "  --search-depth D pick moves and TD targets by solver expectimax at depth D, not 1 ply\n"
                "  --alpha-final F  anneal alpha linearly to F over --anneal-hours H\n"
                "  --train-stage K  update only stage K (self-play still plays every stage);\n"
                "                   accumulators are kept for K alone, in FILE.tc.sK\n", argv[0]);
            return 0;
        }
    }

    threads = std::max(1, std::min(threads, 256));
    if (train_stage < -1 || train_stage >= ntuple::N_STAGES) {
        std::fprintf(stderr, "train: --train-stage must be 0..%d\n", ntuple::N_STAGES - 1);
        return 1;
    }
    auto tc_file = [&](const std::string& p) {
        std::string t = ntuple::Network::tc_path(p);
        return train_stage >= 0 ? t + ".s" + std::to_string(train_stage) : t;
    };

    if (alpha < 0.0f) {
        float base = use_tc ? 0.3f : 0.03f;
        alpha = base * std::sqrt(16.0f / float(threads));
    }

    static ntuple::Network net;
    net.tc_decay = tc_decay;
    net.l2 = l2;
    net.l2_center = l2_center;
    net.wd = wd;
    net.wclip = wclip;
    net.sround = sround;
    net.train_stage = train_stage;
    if (use_tc) net.enable_tc();
    bool warm = false;
    if (!resume_path.empty()) {
        std::string err;
        if (net.load(resume_path, &err)) {
            std::printf("resuming from %s\n", resume_path.c_str());
            if (use_tc && tc_state) {
                std::string tcp = tc_file(resume_path), tcerr;
                auto got = net.load_tc(tcp, &tcerr);
                if (got == ntuple::Network::TcLoad::Absent && train_stage >= 0) {
                    tcp = ntuple::Network::tc_path(resume_path);
                    got = net.load_tc(tcp, &tcerr);
                }
                switch (got) {
                case ntuple::Network::TcLoad::Loaded:
                    std::printf("resuming accumulators from %s\n", tcp.c_str());
                    break;
                case ntuple::Network::TcLoad::Absent:
                    warm = true;
                    std::printf("no accumulator sidecar at %s: TC starts from zero "
                                "(first update per weight damped to %.2f, full step after)\n",
                                tcp.c_str(), net.resume_rate);
                    break;
                case ntuple::Network::TcLoad::Rejected:
                    warm = true;
                    std::fprintf(stderr, "train: ignoring accumulator sidecar (%s): "
                                         "starting them from zero\n", tcerr.c_str());
                    break;
                }
            }
        } else {
            std::printf("could not resume (%s): starting from zero\n", err.c_str());
        }
    }

    double weights_mb = double(net.w.size() * sizeof(float)) / (1024.0 * 1024.0);
    std::printf("network        %d patterns x %d cells x %d symmetries = %d features/eval\n",
                ntuple::N_PATTERNS, ntuple::PATTERN_LEN, ntuple::N_SYMMETRY, ntuple::N_FEATURES);
#ifdef NTUPLE_SUM_STAGE
    std::printf("stages         %d (tile sum >= %u -> stage %d, else largest tile from %d)\n",
                ntuple::N_STAGES, ntuple::SUM_STAGE, ntuple::N_STAGES - 1, 1 << ntuple::STAGE_BASE_EXP);
#else
    std::printf("stages         %d (by largest tile, from %d)\n",
                ntuple::N_STAGES, 1 << ntuple::STAGE_BASE_EXP);
#endif
    std::printf("memory         %.0f MB weights", weights_mb);
    const double tc_mb = double(net.tc_acc.size() * sizeof(net.tc_acc[0])) / (1024.0 * 1024.0);
    if (use_tc) std::printf(" + %.0f MB temporal-coherence accumulators", tc_mb);
    std::printf("\n");
    std::printf("training       %llu games, alpha %.4g%s, l2 %g%s, clip %g%s, restart %g, %d thread%s\n\n",
                (unsigned long long)total_games, alpha, use_tc ? " (TC)" : "", l2, l2_center ? " centered" : "", wclip, sround ? ", sround" : "", restart_p,
                threads, threads == 1 ? "" : "s");
    if (eps > 0.0f) std::printf("explore        eps %g\n", eps);
    if (wd > 0.0f) std::printf("weight decay   %g per visit\n", wd);
    if (gwd > 0.0) std::printf("global decay   %g per hour\n", gwd);
    std::vector<uint64_t> hash_before;
    if (train_stage >= 0) {
        std::printf("train-stage    %d (other stages frozen)\n", train_stage);
        for (int s = 0; s < ntuple::N_STAGES; ++s) hash_before.push_back(stage_hash(net, s));
    }
    if (alpha_final >= 0.0f && anneal_hours > 0.0)
        std::printf("anneal         alpha %.4g -> %.4g over %gh\n", alpha, alpha_final, anneal_hours);

    const bool warming = warm && tc_warmup_seconds > 0.0;
    if (warming) {
        net.frozen.store(true);
        std::printf("tc warmup      %.0fs with the weights frozen, then training\n\n", tc_warmup_seconds);
    }

    Stats stats;
    std::atomic<bool> abort_flag{false};
    std::atomic<uint64_t> issued{0};
    std::mutex report_mutex;
    Window last;
    auto t_start = std::chrono::steady_clock::now();
    auto t_last = t_start;
    auto last_save = t_start, last_gwd = t_start;
    auto last_tc_save = t_start;

    auto splitmix64 = [](uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        uint64_t z = x;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    uint64_t base_seed = have_seed ? cli_seed : uint64_t(std::random_device{}());

    if (!replay_file.empty()) {
        struct Rec { int32_t k, move; float v; uint32_t sum; Board before, after; };
        std::vector<Rec> rs;
        if (std::FILE* f = std::fopen(replay_file.c_str(), "rb")) {
            Rec r;
            while (std::fread(&r, sizeof(r), 1, f) == 1) rs.push_back(r);
            std::fclose(f);
        }
        if (rs.empty()) { std::fprintf(stderr, "train: no records in %s\n", replay_file.c_str()); return 1; }
        std::sort(rs.begin(), rs.end(), [](const Rec& x, const Rec& y) { return x.k != y.k ? x.k < y.k : x.move < y.move; });
        std::vector<float> rew(rs.size(), 0.0f);
        for (size_t i = 0; i < rs.size(); ++i)
            for (int d = 0; d < 4; ++d) {
                MoveOut m = apply_move(d, rs[i].before);
                if (m.moved && m.board == rs[i].after) { rew[i] = float(m.reward); break; }
            }
        std::printf("replay         %zu records from %s, %d passes\n", rs.size(), replay_file.c_str(), replay_passes);
        net.frozen.store(false);
        for (int p = 0; p < replay_passes; ++p) {
            double err = 0, val = 0; size_t n = 0;
            for (size_t i = rs.size(); i-- > 0;) {
                const bool next = i + 1 < rs.size() && rs[i + 1].k == rs[i].k;
                if (next && rs[i + 1].move != rs[i].move + 1) continue;
                float t = next ? rew[i + 1] + net.value(dg(rs[i + 1].after)) : 0.0f;
                Board a = dg(rs[i].after);
                float v = net.value(a);
                err += std::fabs(t - v); val += v; ++n;
                net.update_toward(a, t, alpha);
            }
            std::printf("pass %d         mean |td| %.1f   mean V %.1f   over %zu\n", p + 1, err / double(n), val / double(n), n);
            std::fflush(stdout);
        }
        net.save(out_path);
        return 0;
    }

    std::vector<Board> file_pool;
    if (!restart_file.empty()) {
        std::FILE* f = std::fopen(restart_file.c_str(), "rb");
        Board b;
        while (f && std::fread(&b, sizeof(b), 1, f) == 1) file_pool.push_back(b);
        if (f) std::fclose(f);
        if (file_pool.empty()) { std::fprintf(stderr, "train: no boards in %s\n", restart_file.c_str()); return 1; }
        std::printf("restart pool   %zu boards from %s\n", file_pool.size(), restart_file.c_str());
    }
    auto worker = [&](int id) {
        seed_rng(splitmix64(base_seed + 0x9E3779B97F4A7C15ULL * uint64_t(id + 1)));
        std::vector<Board> pool;
        uint64_t pr = splitmix64(base_seed ^ (0xA24BAED4963EE407ULL * uint64_t(id + 1)));
        auto prand = [&pr]() { pr ^= pr << 13; pr ^= pr >> 7; pr ^= pr << 17; return pr; };
        NTupleEvaluator ev{&net};
        std::unique_ptr<Search<NTupleEvaluator>> sr;
        if (search_depth > 0) { sr = std::make_unique<Search<NTupleEvaluator>>(ev, 14); sr->depth = search_depth; sr->leaf_dg = g_dg; }
        auto pick = [&](Board b) -> BestMove {
            if (!sr) return greedy(net, b);
            float out[4]; bool legal[4];
            int d = sr->best_move_values(b, out, legal);
            if (d < 0) return {};
            MoveOut m = apply_move(d, b);
            return {d, m.reward, m.board, float(m.reward) + net.value(dg(m.board))};
        };
        struct Step { Board after; float r, v; };
        std::vector<Step> trace;
        float a = alpha;
        auto lambda_update = [&]() {
            float g = trace.back().r + trace.back().v;
            for (size_t k = trace.size() - 1; k-- > 0;)
                g = trace[k].r + (1.0f - lambda) * trace[k].v + lambda * g;
            net.update_toward(trace.front().after, g, a);
            trace.erase(trace.begin());
        };
        for (;;) {
            if (abort_flag.load(std::memory_order_relaxed)) return;
            uint64_t n = issued.fetch_add(1, std::memory_order_relaxed);
            if (n >= total_games) return;
            double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            if (max_seconds > 0.0 && el > max_seconds)
                return;
            if (alpha_final >= 0.0f && anneal_hours > 0.0)
                a = alpha + (alpha_final - alpha) * float(std::min(1.0, el / (anneal_hours * 3600.0)));
            if (warming && el > tc_warmup_seconds && net.frozen.exchange(false))
                std::printf("         tc warmup done after %llu games; weights now train\n",
                            (unsigned long long)stats.games.load());

            const std::vector<Board>& from = file_pool.empty() ? pool : file_pool;
            const bool restarted = !from.empty() && double(prand() >> 11) * 0x1p-53 < restart_p;
            Board s = restarted ? from[prand() % from.size()] : new_game();
            uint64_t score = 0;
            int moves = 0;

            BestMove cur = pick(s);
            if (cur.dir < 0) {
                std::fprintf(stderr, "\ntrain: no legal move on a fresh board: the "
                                     "evaluator has gone non-finite; stopping\n");
                abort_flag.store(true, std::memory_order_relaxed);
                return;
            }

            for (;;) {
                score += cur.reward;
                ++moves;
                Board next_state = spawn_tile(cur.after);

                BestMove nxt = pick(next_state);
                float target = (nxt.dir < 0) ? -terminal_penalty : nxt.value;
                if (lambda == 0.0f) {
                    net.update_toward(dg(cur.after), target, a);
                } else {
                    float r = nxt.dir < 0 ? 0.0f : float(nxt.reward);
                    trace.push_back({dg(cur.after), r, target - r});
                    if (nxt.dir < 0) while (!trace.empty()) lambda_update();
                    else if (int(trace.size()) >= lambda_len) lambda_update();
                }

                if (nxt.dir < 0) {
                    if (!restarted || restart_p >= 1.0f) stats.record(score, moves, max_exp(next_state));
                    break;
                }
                if (restart_p > 0.0f && file_pool.empty() && (prand() & 63) == 0 && ntuple::stage_of(next_state) >= restart_stage) {
                    if (pool.size() < 4096) pool.push_back(next_state);
                    else pool[prand() % pool.size()] = next_state;
                }
                cur = (eps > 0.0f && double(prand() >> 11) * 0x1p-53 < eps) ? random_move(next_state, prand()) : nxt;
                if (act_dg && cur.dir == nxt.dir && max_exp(next_state) >= act_dg) {
                    BestMove g = greedy(net, downgrade(next_state, act_dg));
                    if (g.dir >= 0 && g.dir != cur.dir) {
                        MoveOut m = apply_move(g.dir, next_state);
                        cur = {g.dir, m.reward, m.board, 0.0f};
                    }
                }
            }

            uint64_t done = stats.games.load(std::memory_order_relaxed);
            if (report_every && done % report_every == 0) {
                std::lock_guard<std::mutex> lock(report_mutex);
                Window now = snapshot(stats);
                if (now.games > last.games) {
                    uint64_t dg = now.games - last.games;
                    auto t_now = std::chrono::steady_clock::now();
                    double secs = std::chrono::duration<double>(t_now - t_last).count();

                    std::printf("%8llu games   mean score %8.0f   %5.0f moves   ",
                                (unsigned long long)now.games,
                                double(now.score - last.score) / double(dg),
                                double(now.moves - last.moves) / double(dg));
                    for (int e = Stats::MAX_EXP_BUCKETS - 1; e >= 10; --e) {
                        uint64_t hits = 0;
                        for (int k = e; k < Stats::MAX_EXP_BUCKETS; ++k) hits += now.reached[k] - last.reached[k];
                        if (hits) std::printf("%d:%.0f%% ", tile_value(e), 100.0 * double(hits) / double(dg));
                    }
                    std::printf("  %.0f games/s\n", secs > 0 ? double(dg) / secs : 0.0);
                    std::fflush(stdout);

                    last = now;
                    t_last = t_now;
                }
            }

            if (save_every && done % save_every == 0) {
                std::lock_guard<std::mutex> lock(report_mutex);
                auto now_t = std::chrono::steady_clock::now();
                if (min_save_seconds > 0.0 &&
                    std::chrono::duration<double>(now_t - last_save).count() < min_save_seconds)
                    continue;
                last_save = now_t;
                if (abort_flag.load(std::memory_order_relaxed)) return;
                double worst = 0.0;
                uint64_t over = 0;
                if (!weights_sane(net, &worst, 1, &over)) {
                    std::fprintf(stderr, "\ntrain: weights diverged (max |w| = %.3g, %llu past the "
                                         "sane bound): stopping without overwriting %s\n",
                                 worst, (unsigned long long)over, out_path.c_str());
                    abort_flag.store(true, std::memory_order_relaxed);
                    return;
                }
                if (gwd > 0.0) {
                    double h = std::chrono::duration<double>(now_t - last_gwd).count() / 3600.0;
                    float f = float(std::max(0.0, 1.0 - gwd * h));
                    size_t a = train_stage >= 0 ? size_t(train_stage) * ntuple::STAGE_SIZE : 0;
                    size_t e = train_stage >= 0 ? a + ntuple::STAGE_SIZE : net.w.size();
                    for (size_t i = a; i < e; ++i) net.w[i] *= f;
                    last_gwd = now_t;
                }
                int promoted = net.promote_stages();
                if (promoted)
                    std::printf("         seeded %d new stage%s from the stage below\n",
                                promoted, promoted == 1 ? "" : "s");
                net.save(out_path);
                bool tc_due = tc_save_seconds > 0.0 &&
                    std::chrono::duration<double>(now_t - last_tc_save).count() >= tc_save_seconds;
                if (use_tc && tc_state && (tc_state_every_save || tc_due)) {
                    net.save_tc(tc_file(out_path));
                    last_tc_save = now_t;
                }
            }
        }
    };

    std::vector<std::thread> pool;
    for (int i = 1; i < threads; ++i) pool.emplace_back(worker, i);
    worker(0);
    for (auto& t : pool) t.join();

    if (train_stage >= 0) {
        bool same = true;
        std::printf("\nstage hashes   (%llu updates skipped on other stages)\n",
                    (unsigned long long)net.stage_skipped.load());
        for (int s = 0; s < ntuple::N_STAGES; ++s) {
            uint64_t h = stage_hash(net, s);
            bool changed = h != hash_before[s];
            if (s != train_stage && changed) same = false;
            std::printf("  stage %d  %016llx -> %016llx  %s\n", s,
                        (unsigned long long)hash_before[s], (unsigned long long)h,
                        s == train_stage ? (changed ? "trained" : "unchanged (trained stage)")
                                         : (changed ? "CHANGED" : "unchanged"));
        }
        std::printf("other stages   %s\n", same ? "unchanged" : "CHANGED");
    }

    double max_abs = 0.0;
    uint64_t nonfinite = 0, over_bound = 0;
    for (float v : net.w) {
        if (!std::isfinite(v)) { ++nonfinite; continue; }
        double a = std::fabs(double(v));
        if (a > max_abs) max_abs = a;
        if (a > MAX_SANE_WEIGHT) ++over_bound;
    }
    const bool past_bound = over_bound > 0;
    std::printf("\nweight range   max |w| = %.3g   (%llu past the sane bound of %.3g)\n",
                max_abs, (unsigned long long)over_bound, MAX_SANE_WEIGHT);
    if (nonfinite || max_abs > HARD_DIVERGENCE || past_bound || abort_flag.load()) {
        const char* why = nonfinite                  ? "non-finite weights"
                        : max_abs > HARD_DIVERGENCE  ? "weights blew up (finite, but far past any real score)"
                        : past_bound                 ? "weights past the sane bound (the distribution is inflating)"
                                                     : "a worker aborted";
        std::fprintf(stderr,
                     "\ntrain: %s: %llu non-finite, max |w| = %.3g.\n"
                     "       NOT overwriting %s; the last good checkpoint is preserved.\n"
                     "       Lower --alpha or the thread count. netscan.py on the last few\n"
                     "       snapshots will show whether mean |w| has been climbing.\n",
                     why, (unsigned long long)nonfinite, max_abs, out_path.c_str());
        return 2;
    }

    if (!net.save(out_path)) {
        std::fprintf(stderr, "train: failed to write %s\n", out_path.c_str());
        return 1;
    }
    if (use_tc && tc_state) {
        std::string tcp = tc_file(out_path);
        if (net.save_tc(tcp))
            std::printf("accumulators   %s (%.0f MB)\n", tcp.c_str(), tc_mb);
        else
            std::fprintf(stderr, "train: failed to write %s: the weights are safe, "
                                 "the next resume just starts TC from zero\n", tcp.c_str());
    }

    if (!tc_hist_path.empty() && net.tc) {
        const int NBINS = 256;
        std::vector<uint64_t> bins(NBINS, 0);
        uint64_t unvisited = 0, counted = 0;
        for (const auto& a : net.tc_acc) {
            if (!(a.abs > 0.0f)) { ++unvisited; continue; }
            float r = std::fabs(a.net) / a.abs;
            if (!(r >= 0.0f)) r = 0.0f;
            if (r > 1.0f) r = 1.0f;
            int b = int(r * float(NBINS));
            if (b >= NBINS) b = NBINS - 1;
            ++bins[b];
            ++counted;
        }
        std::FILE* hf = std::fopen(tc_hist_path.c_str(), "w");
        if (hf) {
            std::fprintf(hf, "# temporal-coherence step ratio |net|/abs, %d linear bins over [0,1]\n", NBINS);
            std::fprintf(hf, "# weights %zu   visited %llu   never-visited-since-resume %llu\n",
                         net.tc_acc.size(), (unsigned long long)counted, (unsigned long long)unvisited);
            std::fprintf(hf, "bin\tlow\thigh\tcount\n");
            for (int b = 0; b < NBINS; ++b)
                std::fprintf(hf, "%d\t%.6f\t%.6f\t%llu\n", b, double(b) / NBINS,
                             double(b + 1) / NBINS, (unsigned long long)bins[b]);
            std::fclose(hf);
        }
        std::printf("\ntc ratios      %llu visited, %llu untouched since resume\n",
                    (unsigned long long)counted, (unsigned long long)unvisited);
        if (counted) {
            const double qs[] = {0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99};
            std::printf("               ");
            uint64_t cum = 0; size_t qi = 0;
            for (int b = 0; b < NBINS && qi < sizeof(qs) / sizeof(qs[0]); ++b) {
                cum += bins[b];
                while (qi < sizeof(qs) / sizeof(qs[0]) &&
                       double(cum) >= qs[qi] * double(counted)) {
                    std::printf("p%02.0f=%.3f  ", qs[qi] * 100.0, double(b + 1) / NBINS);
                    ++qi;
                }
            }
            std::printf("\n");
        }
    }

    Window final = snapshot(stats);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    std::printf("\ndone           %llu games in %.0fs\n", (unsigned long long)final.games, secs);
    if (final.games)
        std::printf("mean score     %.0f\n", double(final.score) / double(final.games));
    std::printf("weights        %s\n", out_path.c_str());
    std::printf("\nnow run:       ./solver\n");
    return 0;
}
