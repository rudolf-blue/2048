#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "board_cfg.h"
#ifndef TILE16
#include "mlp.h"
#endif
#include "ntuple.h"
#ifdef DUAL_NET
#include "ntuple2.h"
#endif
#include "render.h"
#include "search.h"
#ifdef TILE16
#include "etable.h"
#endif

struct Options {
    int   games      = 1;
    int   workers    = 1;
    uint64_t seed    = 0;
    bool  seeded     = false;
    int   depth      = 0;
    int   max_depth  = 4;
    int   tt_bits    = 21;
    int   tt_ways    = 1;
    bool  tt_keep    = false;
    bool  tt_max     = false;
    bool  tt_stats   = false;
    int   dump_every = 50;
    int   dump_min_exp = 14;
    uint64_t dump_sum = 0;
    int   search_threads = 1;
    double move_ms = 0.0;
    float leaf_floor = -1e30f;
    int   downgrade = 0;
    bool  dg_low = false;
    float goal_value = 0.0f;
    int   ext_empty = 0;
    float ext_cut = 0.0f;
    float apart_pen = 0.0f;
    uint64_t apart_sum = 0;
    float layout_pen = 0.0f;
    uint64_t layout_sum = 0;
    int   layout_mask = 3;
    int   downgrade_leaf = 0;
    uint64_t dg_max_sum = 0;
    uint64_t stop_sum = 0;
    bool  dead_set = false;
    float dead_value = 0.0f;
    uint64_t endgame_sum = 0;
    uint64_t deep_sum = 0;
    int   deep_depth = 0;
    uint64_t net2_sum = 0;
    uint64_t blend_sum = 0;
    float    blend_w = 0.5f;
    float deep_cutoff = 0.0f;
    bool  dg_diag = false;
    float cutoff     = 3e-3f;
    bool  headless   = false;
    bool  quiet      = false;
    bool  bench      = false;
    bool  tsv        = false;
    bool  probe      = false;
    bool  bestmove   = false;
    bool  greedy     = false;
    double max_seconds = 0.0;
    int   bench_moves = 2000;
};

static int pick_depth(const Options& o, Board b) {
    if (o.greedy) return 0;
    if (o.depth > 0) return o.depth;
    int d = count_distinct(b) - 2;
    return std::max(2, std::min(o.max_depth, d));
}

struct GameResult {
    uint64_t score = 0;
    int      max_exponent = 0;
    uint64_t board_sum = 0;
    int      moves = 0;
    uint64_t leaves = 0;
    double   seconds = 0.0;
    uint64_t tt_probes = 0;
    uint64_t tt_hits = 0;
    uint64_t tt_collisions = 0;
    bool     handoff = false;
    bool     dumped = false;
    Board    board = 0;
};

static std::FILE* g_dump = nullptr;
static std::FILE* g_traj = nullptr;
static int g_traj_every = 4;
static unsigned g_traj_min = 0;
static std::mutex g_traj_mu;
struct TrajRec { int32_t k, move; float v; uint32_t sum; Board before, after; };
static std::mutex g_dump_mu;
static std::vector<Board> g_starts;
static long g_start_off = 0;
static std::atomic<uint64_t> g_dg_moves{0}, g_dg_disagree{0};
#ifdef TILE16
struct ETab { ETable t; double tau; uint64_t min, max; };
static std::vector<std::unique_ptr<ETab>> g_et;
static std::atomic<uint64_t> g_et_moves{0}, g_et_fall{0};
#endif

static uint64_t tile_sum(Board b) {
    uint64_t t = 0;
    for (int i = 0; i < 16; ++i) if (tile_at(b, i)) t += uint64_t(1) << tile_at(b, i);
    return t;
}

static uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

template <class Eval>
static int split_best(std::vector<std::unique_ptr<Search<Eval>>>& ss, Board b, int depth) {
    struct Kid { int dir; Board c; float w, p; int t0, t1; };
    struct Task { Board b; float p, rew; };
    std::vector<Kid> kids;
    std::vector<Task> tasks;
    float rew[4] = {0, 0, 0, 0};
    int   n[4] = {0, 0, 0, 0};
    for (int dir = 0; dir < 4; ++dir) {
        MoveOut m = apply_move(dir, b);
        if (!m.moved) continue;
        rew[dir] = float(m.reward);
        Board em = empty_mask(m.board);
        n[dir] = board_popcount(em);
        float share = 1.0f / float(n[dir]);
        for (; em; em &= em - 1) {
            int shift = board_ctz(em);
            kids.push_back({dir, m.board | (Board(1) << shift), 0.9f, share * 0.9f, 0, 0});
            kids.push_back({dir, m.board | (Board(2) << shift), 0.1f, share * 0.1f, 0, 0});
        }
    }
    if (kids.empty()) return -1;
    const bool fine = ss.size() > 1 && depth >= 2 && kids.size() < 4 * ss.size();
    for (auto& k : kids) {
        k.t0 = int(tasks.size());
        if (!fine) { tasks.push_back({k.c, k.p, 0.0f}); k.t1 = k.t0 + 1; continue; }
        for (int d2 = 0; d2 < 4; ++d2) {
            MoveOut m = apply_move(d2, k.c);
            if (m.moved) tasks.push_back({m.board, k.p, float(m.reward)});
        }
        k.t1 = int(tasks.size());
    }
    std::vector<int> ord(tasks.size());
    for (size_t i = 0; i < ord.size(); ++i) ord[i] = int(i);
    std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return tasks[x].p > tasks[y].p; });
    std::vector<float> val(tasks.size());
    std::atomic<size_t> next{0};
    auto work = [&](Search<Eval>* s) {
        for (size_t i; (i = next++) < ord.size();) {
            const Task& t = tasks[ord[i]];
            val[ord[i]] = fine ? s->chance_value(t.b, depth - 1, t.p) : s->max_value(t.b, depth - 1, t.p);
        }
    };
    std::vector<std::thread> th;
    for (size_t k = 1; k < ss.size(); ++k) th.emplace_back(work, ss[k].get());
    work(ss[0].get());
    for (auto& t : th) t.join();
    float total[4] = {0, 0, 0, 0};
    for (auto& k : kids) {
        float v = val[k.t0];
        if (fine) {
            v = -1e30f;
            for (int i = k.t0; i < k.t1; ++i) v = std::max(v, val[i] + (Eval::score_units ? tasks[i].rew : 0.0f));
            if (v == -1e30f) v = ss[0]->use_dead ? ss[0]->dead_value : 0.0f;
        }
        total[k.dir] += k.w * v;
    }
    int best = -1;
    float best_val = -1e30f;
    for (int dir = 0; dir < 4; ++dir) {
        if (!n[dir]) continue;
        float v = total[dir] / float(n[dir]);
        if (Eval::score_units) v += rew[dir];
        if (v > best_val) { best_val = v; best = dir; }
    }
    return best;
}

template <class Eval>
static GameResult play_game(const Eval& eval, const Options& o, bool watch, long start = -1,
                            const GameResult* from = nullptr, uint64_t until = 0) {
    Search<Eval> search(eval, o.tt_bits, o.tt_ways, o.tt_keep, o.tt_max, o.tt_stats);
    search.cutoff = o.cutoff;
    search.leaf_floor = o.leaf_floor;
    search.leaf_dg = o.downgrade_leaf;
    search.leaf_low = o.dg_low;
    search.goal_value = o.goal_value;
    search.ext_empty = o.ext_empty; search.ext_cut = o.ext_cut;
    search.dead_value = o.dead_value;
    const bool split = o.search_threads > 1 || o.move_ms > 0;
    std::vector<std::unique_ptr<Search<Eval>>> ss;
    int sbits = o.tt_bits;
    for (int n = o.search_threads; n > 1; n >>= 1) ++sbits;
    for (int k = 0; split && k < o.search_threads; ++k) {
        ss.push_back(std::make_unique<Search<Eval>>(eval, sbits, o.tt_ways, o.tt_keep, o.tt_max, o.tt_stats,
                                                    k ? ss[0].get() : nullptr));
        ss.back()->cutoff = o.cutoff;
        ss.back()->leaf_floor = o.leaf_floor;
        ss.back()->leaf_dg = o.downgrade_leaf;
        ss.back()->leaf_low = o.dg_low;
        ss.back()->goal_value = o.goal_value;
        ss.back()->ext_empty = o.ext_empty; ss.back()->ext_cut = o.ext_cut;
        ss.back()->dead_value = o.dead_value;
    }
    std::unique_ptr<Search<Eval>> diag;
    if (o.dg_diag && o.downgrade) {
        diag = std::make_unique<Search<Eval>>(eval, o.tt_bits, o.tt_ways, o.tt_keep, o.tt_max, false);
        diag->leaf_floor = o.leaf_floor;
        diag->leaf_dg = o.downgrade;
        diag->dead_value = o.dead_value;
    }

    Board b = from ? from->board : start >= 0 ? g_starts[size_t(start) % g_starts.size()] : new_game();
    GameResult res;
    bool dumped = false;
    if (from) { res.score = from->score; res.moves = from->moves; dumped = from->dumped; }
    auto t0 = std::chrono::steady_clock::now();

    for (;;) {
        uint64_t sum = tile_sum(b);
        if (until && sum >= until) { res.handoff = true; res.board = b; break; }
        const bool deep = o.deep_sum && sum >= o.deep_sum;
        const float cut = deep ? o.deep_cutoff : o.cutoff;
        const bool dead = o.dead_set && sum >= o.endgame_sum;
        search.depth = deep ? o.deep_depth : pick_depth(o, b);
        search.cutoff = cut;
        search.use_dead = dead;
        const float pen = sum >= o.apart_sum ? o.apart_pen : 0.0f;
        const float lay = sum >= o.layout_sum ? o.layout_pen : 0.0f;
        search.apart_pen = pen; search.layout_pen = lay; search.layout_mask = o.layout_mask;
        for (auto& s : ss) {
            s->cutoff = cut; s->use_dead = dead; s->apart_pen = pen;
            s->layout_pen = lay; s->layout_mask = o.layout_mask;
        }
        const bool dg = o.downgrade && (!o.dg_max_sum || sum < o.dg_max_sum);
        Board root = dg ? downgrade(b, o.downgrade) : b;
        int dir = -1;
#ifdef TILE16
        double ep[4];
        for (auto& e : g_et) {
            if (sum < e->min || (e->max && sum > e->max) || !e->t.lookup(b, ep)) continue;
            int d = 0;
            for (int k = 1; k < 4; ++k) if (ep[k] > ep[d]) d = k;
            if (ep[d] >= e->tau && ep[d] > 0) { dir = d; ++g_et_moves; } else ++g_et_fall;
            break;
        }
#endif
        if (dir >= 0) {
        } else if (!split) {
            dir = search.best_move(root);
        } else {
            for (auto& s : ss) s->begin();
            if (o.move_ms <= 0 || deep) {
                dir = split_best(ss, root, search.depth);
            } else {
                auto t1 = std::chrono::steady_clock::now();
                double prev = 0, budget = o.move_ms / 1000.0;
                dir = -1;
                for (int d = 2; d <= 20; ++d) {
                    auto t2 = std::chrono::steady_clock::now();
                    dir = split_best(ss, root, d);
                    search.depth = d;
                    if (dir < 0) break;
                    auto t3 = std::chrono::steady_clock::now();
                    double el = std::chrono::duration<double>(t3 - t2).count();
                    double used = std::chrono::duration<double>(t3 - t1).count();
                    double grow = prev > 0 ? std::max(1.5, el / prev) : 4.0;
                    prev = el;
                    if (used + el * grow > budget) break;
                }
            }
        }
        if (dir < 0) break;

        if (diag && max_exp(b) >= 15) {
            diag->depth = search.depth;
            diag->cutoff = cut;
            diag->use_dead = dead;
            ++g_dg_moves;
            if (diag->best_move(b) != dir) ++g_dg_disagree;
        }

        MoveOut m = apply_move(dir, b);
        if (!m.moved) break;

        res.score += m.reward;
        ++res.moves;
        if (g_traj && sum >= g_traj_min && (res.moves % g_traj_every == 0 || sum >= 65280)) {
            TrajRec t{int32_t(start), res.moves, eval.value(downgrade(m.board, 15)), uint32_t(sum), b, m.board};
            std::lock_guard<std::mutex> lk(g_traj_mu);
            std::fwrite(&t, sizeof(t), 1, g_traj);
        }

        if (o.headless)
            std::printf("S %llx %llu\n", (unsigned long long)m.board, (unsigned long long)res.score);

        b = spawn_tile(m.board);
        if (g_dump && o.dump_sum) {
            uint64_t t = 0;
            for (int i = 0; !dumped && i < 16; ++i) if (tile_at(b, i)) t += uint64_t(1) << tile_at(b, i);
            if (!dumped && t >= o.dump_sum && !game_over(b)) {
                std::lock_guard<std::mutex> lk(g_dump_mu);
                std::fwrite(&b, sizeof(b), 1, g_dump);
                dumped = true;
            }
        } else if (g_dump && res.moves % o.dump_every == 0 && max_exp(b) >= o.dump_min_exp && !game_over(b)) {
            std::lock_guard<std::mutex> lk(g_dump_mu);
            std::fwrite(&b, sizeof(b), 1, g_dump);
        }

        if (watch) {
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            char status[192];
            std::snprintf(status, sizeof(status),
                          "%smove %d   ·   depth %d   ·   %.0f pos/s%s",
                          ui::c("\033[38;5;242m"), res.moves, search.depth,
                          secs > 0 ? double(search.leaves) / secs : 0.0,
                          ui::c("\033[0m"));
            ui::Panel panel;
            panel.score   = res.score;
            panel.best    = res.score;
            panel.moves   = res.moves;
            panel.max_exp = max_exp(b);
            panel.elapsed = secs;
            panel.mode    = "solver";
            ui::draw(b, panel, status, "solver playing   ·   ctrl-c to stop");
        }

        if (game_over(b)) break;
        if (o.stop_sum && tile_sum(b) >= o.stop_sum) break;
    }

    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    res.max_exponent = max_exp(b);
    res.board_sum = tile_sum(b);
    res.leaves = search.leaves;
    for (auto& x : ss) res.leaves += x->leaves;
    res.tt_probes = search.tt_probes;
    res.tt_hits = search.tt_hits;
    res.tt_collisions = search.tt_collisions;

    res.dumped = dumped;

    if (o.headless && !from && !until)
        std::printf("GAMEOVER %llu %d %d\n", (unsigned long long)res.score,
                    res.max_exponent, res.moves);

    return res;
}

#ifdef DUAL_NET
struct NTupleEvaluator2 {
    static constexpr bool score_units = true;
    const ntuple2::Network* net;
    float value(Board b) const { return net->value(b); }
};

template <class A, class B>
struct DualEval { A a; B b; };

template <class A, class B>
struct MixEval {
    static constexpr bool score_units = true;
    A a; B b; float w;
    float value(Board x) const { return (1 - w) * a.value(x) + w * b.value(x); }
};

template <class A, class B>
static GameResult play_game(const DualEval<A, B>& d, const Options& o, bool watch, long start = -1) {
    const bool mix = o.blend_sum && o.blend_sum < o.net2_sum;
    GameResult r = play_game(d.a, o, watch, start, nullptr, mix ? o.blend_sum : o.net2_sum);
    if (mix && r.handoff) {
        GameResult m = play_game(MixEval<A, B>{d.a, d.b, o.blend_w}, o, watch, start, &r, o.net2_sum);
        m.leaves += r.leaves; m.seconds += r.seconds;
        m.tt_probes += r.tt_probes; m.tt_hits += r.tt_hits; m.tt_collisions += r.tt_collisions;
        r = m;
    }
    GameResult s = r;
    if (r.handoff) {
        s = play_game(d.b, o, watch, start, &r);
        s.leaves += r.leaves; s.seconds += r.seconds;
        s.tt_probes += r.tt_probes; s.tt_hits += r.tt_hits; s.tt_collisions += r.tt_collisions;
    }
    if (o.headless)
        std::printf("GAMEOVER %llu %d %d\n", (unsigned long long)s.score, s.max_exponent, s.moves);
    return s;
}
#endif

template <class Eval>
static void run_bestmove(const Eval& eval, const Options& o) {
    Search<Eval> search(eval, o.tt_bits, o.tt_ways, o.tt_keep, o.tt_max, o.tt_stats);
    search.cutoff = o.cutoff;
    char line[64];
    while (std::fgets(line, sizeof(line), stdin)) {
        Board b = 0;
        int digits = 0;
        for (char* p = line; std::isxdigit(static_cast<unsigned char>(*p)); ++p, ++digits)
            b = (b << 4) | Board(std::isdigit(static_cast<unsigned char>(*p)) ? *p - '0' : (*p | 32) - 'a' + 10);
        if (!digits) continue;
        search.depth = pick_depth(o, b);
        int dir = search.best_move(b);
        std::printf("%c\n", dir < 0 ? '-' : DIR_CHAR[dir]);
    }
    std::fflush(stdout);
}

template <class Eval>
static void run_probe(const Eval& eval) {
    char line[64];
    while (std::fgets(line, sizeof(line), stdin)) {
        Board b = 0;
        int digits = 0;
        for (char* p = line; std::isxdigit(static_cast<unsigned char>(*p)); ++p, ++digits)
            b = (b << 4) | Board(std::isdigit(static_cast<unsigned char>(*p)) ? *p - '0' : (*p | 32) - 'a' + 10);
        if (!digits) continue;
        std::printf("%.6f\n", eval.value(b));
    }
    std::fflush(stdout);
}

template <class Eval>
static void run_bench(const Eval& eval, const Options& o) {
    Search<Eval> search(eval, o.tt_bits, o.tt_ways, o.tt_keep, o.tt_max, o.tt_stats);
    search.cutoff = o.cutoff;

    Board b = new_game();
    int moves = 0;
    auto t0 = std::chrono::steady_clock::now();

    while (moves < o.bench_moves) {
        search.depth = pick_depth(o, b);
        int dir = search.best_move(b);
        if (dir < 0) { b = new_game(); continue; }
        MoveOut m = apply_move(dir, b);
        if (!m.moved) { b = new_game(); continue; }
        b = spawn_tile(m.board);
        ++moves;
        if (game_over(b)) b = new_game();
    }

    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("moves          %d in %.2fs  (%.1f moves/s)\n", moves, secs, moves / secs);
    std::printf("positions      %llu evaluated  (%.2f M/s)\n",
                (unsigned long long)search.leaves, double(search.leaves) / secs / 1e6);
    std::printf("chance nodes   %llu expanded   (%.2f M/s)\n",
                (unsigned long long)search.visits, double(search.visits) / secs / 1e6);

    if (o.tt_stats) {
        double rate = search.tt_probes > 0
                    ? 100.0 * double(search.tt_hits) / double(search.tt_probes) : 0.0;
        std::fprintf(stderr, "tt-stats probes=%llu hits=%llu collisions=%llu hit_rate=%.4f\n",
                     (unsigned long long)search.tt_probes, (unsigned long long)search.tt_hits,
                     (unsigned long long)search.tt_collisions, rate);
    }
}

template <class Eval>
static void run_workers(const Eval& eval, const Options& o) {
    std::mutex out;
    auto start = std::chrono::steady_clock::now();
    auto work = [&](int w) {
        if (o.seeded) seed_rng(o.seed + uint64_t(w) * 7919);
        for (int g = 0; g < o.games; ++g) {
            if (o.max_seconds > 0.0 && g > 0 &&
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
                    > o.max_seconds)
                break;
            long k = g_starts.empty() ? -1 : g_start_off + long(w - 1) * o.games + g;
            if (k >= 0 && o.seeded) seed_rng(splitmix64(o.seed ^ uint64_t(k) * 0x9E3779B97F4A7C15ULL));
            GameResult r = play_game(eval, o, false, k);
            std::lock_guard<std::mutex> lk(out);
            std::printf("%llu\t%d\t%d\t%.2f\t%llu\t%ld\n", (unsigned long long)r.score,
                        r.max_exponent, r.moves, r.seconds, (unsigned long long)r.board_sum, k);
            std::fflush(stdout);
        }
    };
    std::vector<std::thread> pool;
    for (int w = 1; w <= o.workers; ++w) pool.emplace_back(work, w);
    for (auto& t : pool) t.join();
}

template <class Eval>
static void run_games(const Eval& eval, const Options& o, const char* eval_name) {
    if (o.workers > 1 || !g_starts.empty()) { run_workers(eval, o); return; }
    if (o.games == 1 && !o.headless && !o.quiet) {
        ui::hide_cursor();
        ui::clear_screen();
        GameResult r = play_game(eval, o, true);
        ui::show_cursor();
        std::printf("\n  %s · %d moves · score %s · best tile %d · %.1fs\n\n",
                    eval_name, r.moves, ui::group(r.score).c_str(),
                    tile_value(r.max_exponent), r.seconds);
        return;
    }

    std::vector<GameResult> results;
    uint64_t total_score = 0, total_leaves = 0;
    double total_secs = 0.0;
    int hist[17] = {0};

    auto batch_start = std::chrono::steady_clock::now();
    for (int g = 0; g < o.games; ++g) {
        if (o.max_seconds > 0.0 && g > 0 &&
            std::chrono::duration<double>(std::chrono::steady_clock::now() - batch_start).count()
                > o.max_seconds)
            break;
        GameResult r = play_game(eval, o, false);
        results.push_back(r);
        total_score  += r.score;
        total_leaves += r.leaves;
        total_secs   += r.seconds;
        if (r.max_exponent < 17) ++hist[r.max_exponent];
        if (o.tsv) {
            std::printf("%llu\t%d\t%d\t%.2f\t%llu\n", (unsigned long long)r.score,
                        r.max_exponent, r.moves, r.seconds, (unsigned long long)r.board_sum);
            std::fflush(stdout);
        } else if (!o.quiet && !o.headless) {
            std::fprintf(stderr, "game %d/%d  score %llu  best %d\n",
                         g + 1, o.games, (unsigned long long)r.score,
                         tile_value(r.max_exponent));
        }
    }

    if (o.tt_stats) {
        uint64_t probes = 0, hits = 0, collisions = 0;
        for (auto& r : results) {
            probes += r.tt_probes; hits += r.tt_hits; collisions += r.tt_collisions;
        }
        double rate = probes > 0 ? 100.0 * double(hits) / double(probes) : 0.0;
        std::fprintf(stderr, "tt-stats probes=%llu hits=%llu collisions=%llu hit_rate=%.4f\n",
                     (unsigned long long)probes, (unsigned long long)hits,
                     (unsigned long long)collisions, rate);
    }

    if (o.headless || o.tsv) return;

    std::vector<uint64_t> scores;
    for (auto& r : results) scores.push_back(r.score);
    std::sort(scores.begin(), scores.end());

    uint64_t total_moves = 0;
    for (auto& r : results) total_moves += uint64_t(r.moves);
    double secs = total_secs > 0 ? total_secs : 1e-9;

    const uint64_t played = results.size();
    if (played == 0) { std::printf("\nno games completed\n"); return; }

    std::printf("\nevaluator      %s\n", eval_name);
    std::printf("games          %llu", (unsigned long long)played);
    if (played != uint64_t(o.games)) std::printf("  (of %d requested)", o.games);
    std::printf("\n");
    std::printf("mean score     %s\n", ui::group(total_score / played).c_str());
    std::printf("median score   %s\n", ui::group(scores[scores.size() / 2]).c_str());
    std::printf("best score     %s\n", ui::group(scores.back()).c_str());
    std::printf("speed          %.1f moves/s, %.2f M positions/s\n",
                double(total_moves) / secs, double(total_leaves) / secs / 1e6);

    std::printf("reach rate     ");
    int cumulative = 0;
    for (int e = 16; e >= 7; --e) {
        cumulative += hist[e];
        if (cumulative == 0) continue;
        std::printf("%d:%.0f%%  ", tile_value(e), 100.0 * cumulative / double(played));
    }
    std::printf("\n\n");
}

template <class Eval>
static void dispatch(const Eval& eval, const Options& o, const char* name) {
    if      (o.bestmove) run_bestmove(eval, o);
    else if (o.probe)    run_probe(eval);
    else if (o.bench)    run_bench(eval, o);
    else                 run_games(eval, o, name);
    if (o.dg_diag)
        std::fprintf(stderr, "dg-diag moves %llu disagree %llu\n",
                     (unsigned long long)g_dg_moves, (unsigned long long)g_dg_disagree);
}

#ifdef DUAL_NET
template <class A, class B>
static void dispatch(const DualEval<A, B>& d, const Options& o, const char* name) {
    run_games(d, o, name);
}
#endif

int main(int argc, char* argv[]) {
    init_tables();
#ifndef TILE16
    heur::init();
#endif

    Options o;
    std::string ntuple_path = "ntuple.bin";
    std::string mlp_path, net2_path;
    bool force_heuristic = false;

    for (int i = 1; i < argc; ++i) {
        auto arg = [&](const char* name) { return std::strcmp(argv[i], name) == 0; };
        if      (arg("--games")     && i + 1 < argc) o.games      = std::atoi(argv[++i]);
        else if (arg("--depth")     && i + 1 < argc) o.depth      = std::atoi(argv[++i]);
        else if (arg("--max-depth") && i + 1 < argc) o.max_depth  = std::atoi(argv[++i]);
        else if (arg("--tt-bits")   && i + 1 < argc) o.tt_bits    = std::atoi(argv[++i]);
        else if (arg("--tt-ways")   && i + 1 < argc) o.tt_ways    = std::atoi(argv[++i]);
        else if (arg("--tt-keep"))   o.tt_keep  = true;
        else if (arg("--tt-max"))    o.tt_max   = true;
        else if (arg("--tt-stats"))  o.tt_stats = true;
        else if (arg("--cutoff")    && i + 1 < argc) o.cutoff     = float(std::atof(argv[++i]));
        else if (arg("--weights")   && i + 1 < argc) ntuple_path  = argv[++i];
        else if (arg("--net2")      && i + 1 < argc) net2_path    = argv[++i];
        else if (arg("--net2-sum")  && i + 1 < argc) o.net2_sum   = std::strtoull(argv[++i], nullptr, 10);
        else if (arg("--blend")     && i + 1 < argc) {
            unsigned long long bs = 0; float bw = 0.5f;
            std::sscanf(argv[++i], "%llu:%f", &bs, &bw);
            o.blend_sum = bs; o.blend_w = bw;
        }
        else if (arg("--mlp")       && i + 1 < argc) mlp_path     = argv[++i];
        else if (arg("--seed")      && i + 1 < argc) { o.seed = std::strtoull(argv[++i], nullptr, 10); o.seeded = true; seed_rng(o.seed); }
        else if (arg("--workers")   && i + 1 < argc) o.workers    = std::atoi(argv[++i]);
        else if (arg("--bench-moves") && i + 1 < argc) o.bench_moves = std::atoi(argv[++i]);
        else if (arg("--heuristic")) force_heuristic = true;
        else if (arg("--headless"))  { o.headless = true; o.quiet = true; }
        else if (arg("--tsv"))       { o.tsv = true; o.quiet = true; }
        else if (arg("--probe"))     { o.probe = true; o.quiet = true; }
        else if (arg("--bestmove"))  { o.bestmove = true; o.quiet = true; }
        else if (arg("--greedy"))    o.greedy = true;
        else if (arg("--dump-traj") && i + 1 < argc) {
            char f[512] = {};
            std::sscanf(argv[++i], "%511[^:]:%d:%u", f, &g_traj_every, &g_traj_min);
            if (!(g_traj = std::fopen(f, "ab")) || g_traj_every < 1) { std::perror("--dump-traj"); return 1; }
        }
        else if (arg("--dump")      && i + 1 < argc) { g_dump = std::fopen(argv[++i], "ab"); if (!g_dump) { std::perror("--dump"); return 1; } }
        else if (arg("--dump-every") && i + 1 < argc) o.dump_every = std::max(1, std::atoi(argv[++i]));
        else if (arg("--dump-sum") && i + 1 < argc) o.dump_sum = std::strtoull(argv[++i], nullptr, 10);
        else if (arg("--dump-min-exp") && i + 1 < argc) o.dump_min_exp = std::atoi(argv[++i]);
        else if (arg("--search-threads") && i + 1 < argc) o.search_threads = std::max(1, std::atoi(argv[++i]));
        else if (arg("--move-ms") && i + 1 < argc) o.move_ms = std::atof(argv[++i]);
        else if (arg("--leaf-floor") && i + 1 < argc) o.leaf_floor = float(std::atof(argv[++i]));
        else if (arg("--downgrade") && i + 1 < argc) o.downgrade = std::atoi(argv[++i]);
        else if (arg("--downgrade-leaf") && i + 1 < argc) o.downgrade_leaf = std::atoi(argv[++i]);
        else if (arg("--dg-low")) o.dg_low = true;
        else if (arg("--layout-pen") && i + 1 < argc) {
            unsigned long long a = 0;
            std::sscanf(argv[++i], "%f:%llu:%d", &o.layout_pen, &a, &o.layout_mask);
            o.layout_sum = a;
        }
        else if (arg("--apart-pen") && i + 1 < argc) {
            unsigned long long a = 0;
            std::sscanf(argv[++i], "%f:%llu", &o.apart_pen, &a);
            o.apart_sum = a;
        }
        else if (arg("--danger") && i + 1 < argc) std::sscanf(argv[++i], "%d:%f", &o.ext_empty, &o.ext_cut);
        else if (arg("--goal-value") && i + 1 < argc) o.goal_value = float(std::atof(argv[++i]));
        else if (arg("--dg-max-sum") && i + 1 < argc) o.dg_max_sum = std::strtoull(argv[++i], nullptr, 10);
        else if (arg("--stop-sum") && i + 1 < argc) o.stop_sum = std::strtoull(argv[++i], nullptr, 10);
        else if (arg("--dead-value") && i + 1 < argc) { o.dead_value = float(std::atof(argv[++i])); o.dead_set = true; }
        else if (arg("--endgame-sum") && i + 1 < argc) o.endgame_sum = std::strtoull(argv[++i], nullptr, 10);
        else if (arg("--deep-sum") && i + 1 < argc) {
            unsigned long long s = 0;
            if (std::sscanf(argv[++i], "%llu:%d:%f", &s, &o.deep_depth, &o.deep_cutoff) != 3 || o.deep_depth < 1) {
                std::fprintf(stderr, "--deep-sum wants S:D:C, e.g. 60000:5:1e-3\n");
                return 1;
            }
            o.deep_sum = s;
        }
        else if (arg("--dg-diag")) o.dg_diag = true;
#ifdef TILE16
        else if (arg("--etable") && i + 1 < argc) {
            std::string a = argv[++i];
            size_t c = a.find(':');
            unsigned long long ms = 0, mx = 0;
            auto e = std::make_unique<ETab>();
            if (c == std::string::npos || std::sscanf(a.c_str() + c + 1, "%lf:%llu:%llu", &e->tau, &ms, &mx) < 1
                || !e->t.load(a.substr(0, c).c_str())) {
                std::fprintf(stderr, "--etable: bad FILE:TAU[:MINSUM[:MAXSUM]] or table %s\n", a.c_str());
                return 1;
            }
            e->min = ms; e->max = mx;
            std::fprintf(stderr, "etable %s g %d tau %g sums %llu..%llu\n", a.substr(0, c).c_str(), e->t.g, e->tau, ms, mx);
            if (g_et.empty()) std::atexit([] { std::fprintf(stderr, "etable moves %llu fallback %llu\n",
                                          (unsigned long long)g_et_moves, (unsigned long long)g_et_fall); });
            g_et.push_back(std::move(e));
            for (auto& x : g_et) for (auto& y : g_et)
                if (x != y && x->t.chained && !x->t.nx && x->t.chain(&y->t)) std::fprintf(stderr, "etable g %d chained to g %d\n", x->t.g, y->t.g);
        }
#endif
        else if (arg("--start-file") && i + 1 < argc) {
            std::FILE* f = std::fopen(argv[++i], "rb");
            if (!f) { std::perror("--start-file"); return 1; }
            for (Board x; std::fread(&x, sizeof(x), 1, f) == 1;) g_starts.push_back(x);
            std::fclose(f);
            if (g_starts.empty()) { std::fprintf(stderr, "--start-file: no boards\n"); return 1; }
        }
        else if (arg("--start-offset") && i + 1 < argc) g_start_off = std::atol(argv[++i]);
        else if (arg("--max-seconds") && i + 1 < argc) o.max_seconds = std::atof(argv[++i]);
        else if (arg("--quiet"))     o.quiet = true;
        else if (arg("--bench"))     o.bench = true;
        else if (arg("--help") || arg("-h")) {
            std::printf(
                "usage: %s [options]\n"
                "  --games N        play N games and report statistics\n"
                "  --depth N        fixed search depth (default: adapt to distinct tiles)\n"
                "  --max-depth N    cap for adaptive depth (default 4)\n"
                "  --cutoff F       probability cutoff for branch pruning (default 3e-3)\n"
                "  --tt-bits N      transposition table size, 2^N entries (default 21)\n"
                "  --tt-ways N      entries per TT bucket: 1, 2, 4, or 8 (default 1, direct-mapped)\n"
                "  --tt-keep        keep the TT across moves, not just within one (default off)\n"
                "  --tt-max         also cache max-node values, not only chance nodes (default off)\n"
                "  --tt-stats       print TT probes/hits/collisions/hit-rate to stderr when done\n"
                "  --weights FILE   n-tuple weights (default ntuple.bin)\n"
                "  --net2 FILE      second n-tuple net (DUAL_NET build), used from --net2-sum on\n"
                "  --net2-sum S     switch to --net2 once the root's tiles sum to S\n"
                "  --blend S:W      from sum S to --net2-sum, leaves mix the nets, W on --net2\n"
                "  --mlp FILE       use the dense MLP from train.py instead\n"
                "  --heuristic      use the hand-tuned evaluator, no network\n"
                "  --headless       emit the S/GAMEOVER training protocol\n"
                "  --tsv            one line per game: score, max exponent, moves, seconds\n"
                "  --max-seconds F  stop starting new games after F seconds, finish the current one\n"
                "  --workers K      K threads, one network: thread i is seed + i*7919 (tsv out)\n"
                "  --bench          measure search throughput\n"
                "  --probe          read hex boards on stdin, print evaluator values\n"
                "  --bestmove       read hex boards on stdin, print the chosen move\n"
                "  --greedy         no search: rank moves by the evaluator alone (1 ply)\n"
                "  --dump F         append a board every --dump-every N moves (50) once the\n"
                "                   largest tile is 2^--dump-min-exp E (14) to F, raw\n"
                "  --search-threads N  split each move's search over N threads\n"
                "  --move-ms T      deepen from depth 2 while the next depth fits in T ms\n"
                "  --leaf-floor F   clamp evaluator leaves to at least F\n"
                "  --dump-sum S     with --dump, write only each game's first board with tiles summing to S\n"
                "  --start-file F   start games from the raw boards in F (one 6th TSV column: the index)\n"
                "  --start-offset K first board index for worker 1\n"
                "  --downgrade E    once the largest tile is 2^E, search a root with every tile\n"
                "                   above the largest missing one halved (Guei; 15 = 32768)\n"
                "  --downgrade-leaf E  search the real root, evaluate each leaf downgraded at 2^E\n"
                "  --dg-low         with --downgrade-leaf, close the lowest gap, not the highest\n"
                "  --goal-value G   value any leaf holding a 65536 tile at G\n"
                "  --apart-pen V:S  once the root sums to S, leaves whose top two tiles aren't adjacent cost V\n"
                "  --layout-pen V:S[:M]  from sum S, leaves with a big tile behind a full edge line cost V\n"
                "  --danger E:C     use cutoff C at chance nodes with at most E empty cells\n"
                "  --dg-max-sum S   only apply --downgrade while the root's tiles sum below S\n"
                "  --stop-sum S     end a game once its tiles sum to at least S\n"
                "  --dead-value V   value a dead node at V instead of 0\n"
                "  --endgame-sum S  only use --dead-value once the root's tiles sum to S\n"
                "  --deep-sum S:D:C once the root sums to S, search at depth D with cutoff C\n"
                "  --etable F:T[:S[:X]] TILE16: for sums S..X, play the endgame table's move when its P >= T\n"
                "  --dg-diag        with --downgrade, count moves (max tile 2^15+) where\n"
                "                   --downgrade-leaf would move differently, to stderr\n"
                "  --seed N         seed the tile-spawn RNG\n", argv[0]);
            return 0;
        }
        else { std::fprintf(stderr, "solver: unknown argument %s\n", argv[i]); return 1; }
    }

    o.tt_bits = std::max(10, std::min(26, o.tt_bits));
    if (o.tt_ways != 1 && o.tt_ways != 2 && o.tt_ways != 4 && o.tt_ways != 8) {
        std::fprintf(stderr, "solver: --tt-ways must be 1, 2, 4, or 8 (got %d)\n", o.tt_ways);
        return 1;
    }
    if (o.workers > 1 && !o.tsv) {
        std::fprintf(stderr, "solver: --workers prints per-game lines only; add --tsv\n");
        return 1;
    }
    if (o.games < 1) {
        std::fprintf(stderr, "solver: --games must be >= 1\n");
        return 1;
    }
#ifdef TILE16
    for (auto& e : g_et) if (e->t.chained && !e->t.nx) {
        std::fprintf(stderr, "solver: chained table g %d needs its next table, add another --etable\n", e->t.g);
        return 1;
    }
#endif

#ifdef TILE16
    if (!mlp_path.empty()) {
        std::fprintf(stderr, "solver: the TILE16 build evaluates n-tuple weights only\n");
        return 1;
    }
    if (force_heuristic) {
        dispatch(heur::Evaluator{}, o, "heuristic");
        return 0;
    }
#else
    if (force_heuristic) {
        dispatch(heur::Evaluator{}, o, "heuristic");
        return 0;
    }

    if (!mlp_path.empty()) {
        static mlp::Network net;
        std::string err;
        if (!net.load(mlp_path, &err)) {
            std::fprintf(stderr, "solver: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "solver: loaded MLP weights from %s\n", mlp_path.c_str());
        dispatch(MlpEvaluator{&net}, o, "mlp");
        return 0;
    }
#endif

    if (net2_path.empty() != !o.net2_sum) {
        std::fprintf(stderr, "solver: --net2 and --net2-sum go together\n");
        return 1;
    }
    if (!net2_path.empty() && (o.bestmove || o.probe || o.bench)) {
        std::fprintf(stderr, "solver: --net2 only works when playing games\n");
        return 1;
    }
#ifndef DUAL_NET
    if (!net2_path.empty()) {
        std::fprintf(stderr, "solver: --net2 needs a -DDUAL_NET build\n");
        return 1;
    }
#endif

    static ntuple::Network net;
    std::string err;
#ifdef NTUPLE_SUM_STAGE
    std::fprintf(stderr, "solver: stage rule: tile sum >= %u -> stage %d, else max tile (from %d, capped at %d)\n",
                 ntuple::SUM_STAGE, ntuple::N_STAGES - 1, 1 << ntuple::STAGE_BASE_EXP, ntuple::N_STAGES - 2);
#endif
    if (net.load(ntuple_path, &err)) {
        std::fprintf(stderr, "solver: loaded n-tuple weights from %s\n", ntuple_path.c_str());
#ifdef DUAL_NET
        if (!net2_path.empty()) {
            static ntuple2::Network net2;
            if (!net2.load(net2_path, &err)) {
                std::fprintf(stderr, "solver: %s\n", err.c_str());
                return 1;
            }
            std::fprintf(stderr, "solver: loaded second net from %s, used from sum %llu\n",
                         net2_path.c_str(), (unsigned long long)o.net2_sum);
            dispatch(DualEval<NTupleEvaluator, NTupleEvaluator2>{{&net}, {&net2}}, o, "n-tuple x2");
            return 0;
        }
#endif
        dispatch(NTupleEvaluator{&net}, o, "n-tuple");
    } else {
#ifdef TILE16
        std::fprintf(stderr, "solver: %s\n", err.c_str());
        return 1;
#else
        if (!net2_path.empty()) {
            std::fprintf(stderr, "solver: %s\n", err.c_str());
            return 1;
        }
        std::fprintf(stderr, "solver: %s, falling back to the heuristic evaluator\n"
                             "        train a network with:  make train && ./train --games 50000\n",
                     err.c_str());
        dispatch(heur::Evaluator{}, o, "heuristic (untrained)");
#endif
    }
    return 0;
}
