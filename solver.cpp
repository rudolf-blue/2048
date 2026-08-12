#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "board.h"
#include "mlp.h"
#include "ntuple.h"
#include "render.h"

namespace heur {

constexpr float LOST_PENALTY  = 200000.0f;
constexpr float EMPTY_WEIGHT  = 270.0f;
constexpr float MERGES_WEIGHT = 700.0f;
constexpr float MONO_WEIGHT   = 47.0f;
constexpr float MONO_POWER    = 4.0f;
constexpr float SUM_WEIGHT    = 11.0f;
constexpr float SUM_POWER     = 3.5f;

inline float row_table[65536];

inline void init() {
    static bool done = false;
    if (done) return;
    done = true;

    for (unsigned row = 0; row < 65536; ++row) {
        int t[4];
        for (int i = 0; i < 4; ++i) t[i] = int((row >> (i * 4)) & 0xF);

        float sum = 0.0f;
        int empty = 0, merges = 0, counter = 0;
        for (int i = 0; i < 4; ++i) {
            int rank = t[i];
            sum += std::pow(float(rank), SUM_POWER);
            if (rank == 0) {
                ++empty;
            } else {
                if (counter > 0 && t[i - 1] == rank) ++counter;
                else counter = 1;
                if (counter == 2) { ++merges; counter = 0; }
            }
        }

        float mono_left = 0.0f, mono_right = 0.0f;
        for (int i = 0; i < 3; ++i) {
            float a = std::pow(float(t[i]),     MONO_POWER);
            float b = std::pow(float(t[i + 1]), MONO_POWER);
            if (a > b) mono_left  += a - b;
            else       mono_right += b - a;
        }

        row_table[row] = LOST_PENALTY
                       + EMPTY_WEIGHT  * float(empty)
                       + MERGES_WEIGHT * float(merges)
                       - MONO_WEIGHT   * std::min(mono_left, mono_right)
                       - SUM_WEIGHT    * sum;
    }
}

struct Evaluator {
    static constexpr bool score_units = false;

    float value(Board b) const {
        Board t = transpose(b);
        return row_table[(b >>  0) & 0xFFFF] + row_table[(b >> 16) & 0xFFFF]
             + row_table[(b >> 32) & 0xFFFF] + row_table[(b >> 48) & 0xFFFF]
             + row_table[(t >>  0) & 0xFFFF] + row_table[(t >> 16) & 0xFFFF]
             + row_table[(t >> 32) & 0xFFFF] + row_table[(t >> 48) & 0xFFFF];
    }
};

}

struct NTupleEvaluator {
    static constexpr bool score_units = true;
    const ntuple::Network* net;
    float value(Board b) const { return net->value(b); }
};

struct MlpEvaluator {
    static constexpr bool score_units = true;
    const mlp::Network* net;
    float value(Board b) const { return net->value(b); }
};

template <class Eval>
class Search {
public:
    Search(const Eval& eval, int tt_bits) : ev_(eval), mask_((size_t(1) << tt_bits) - 1) {
        tt_.assign(mask_ + 1, Entry{});
    }

    int   depth      = 3;
    float cutoff     = 3e-3f;
    uint64_t leaves  = 0;
    uint64_t visits  = 0;

    int best_move(Board b) {
        new_search();
        int best_dir = -1;
        float best_val = -1e30f;
        for (int dir = 0; dir < 4; ++dir) {
            MoveOut m = apply_move(dir, b);
            if (!m.moved) continue;
            float v = expect(m.board, depth, 1.0f);
            if (Eval::score_units) v += float(m.reward);
            if (v > best_val) { best_val = v; best_dir = dir; }
        }
        return best_dir;
    }

private:
    struct Entry {
        Board    board = ~Board(0);
        float    value = 0.0f;
        uint16_t stamp = 0;
        uint8_t  depth = 0;
    };

    const Eval& ev_;
    size_t mask_;
    std::vector<Entry> tt_;
    uint16_t stamp_ = 0;

    void new_search() {
        if (++stamp_ == 0) {
            std::fill(tt_.begin(), tt_.end(), Entry{});
            stamp_ = 1;
        }
    }

    static inline size_t hash(Board b) {
        uint64_t h = b * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 32;
        h *= 0xD6E8FEB86659FD93ULL;
        h ^= h >> 32;
        return size_t(h);
    }

    float expect(Board b, int depth, float cprob) {
        if (depth <= 0 || cprob < cutoff) {
            ++leaves;
            return ev_.value(b);
        }

        size_t slot = hash(b) & mask_;
        Entry& e = tt_[slot];
        if (e.board == b && e.stamp == stamp_ && e.depth >= depth) return e.value;

        ++visits;
        int empties = count_empty(b);
        if (empties == 0) {
            ++leaves;
            return ev_.value(b);
        }

        float share = cprob / float(empties);
        float total = 0.0f;
        for (int i = 0; i < 16; ++i) {
            if (tile_at(b, i)) continue;
            total += 0.9f * max_node(with_tile(b, i, 1), depth - 1, share * 0.9f);
            total += 0.1f * max_node(with_tile(b, i, 2), depth - 1, share * 0.1f);
        }
        float value = total / float(empties);

        e.board = b;
        e.value = value;
        e.stamp = stamp_;
        e.depth = uint8_t(depth);
        return value;
    }

    float max_node(Board b, int depth, float cprob) {
        float best = -1e30f;
        for (int dir = 0; dir < 4; ++dir) {
            MoveOut m = apply_move(dir, b);
            if (!m.moved) continue;
            float v = expect(m.board, depth, cprob);
            if (Eval::score_units) v += float(m.reward);
            if (v > best) best = v;
        }
        if (best == -1e30f) {
            ++leaves;
            return 0.0f;
        }
        return best;
    }
};

struct Options {
    int   games      = 1;
    int   depth      = 0;
    int   max_depth  = 4;
    int   tt_bits    = 21;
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
    if (o.depth > 0) return o.depth;
    int d = count_distinct(b) - 2;
    return std::max(2, std::min(o.max_depth, d));
}

struct GameResult {
    uint64_t score = 0;
    int      max_exponent = 0;
    int      moves = 0;
    uint64_t leaves = 0;
    double   seconds = 0.0;
};

template <class Eval>
static GameResult play_game(const Eval& eval, const Options& o, bool watch) {
    Search<Eval> search(eval, o.tt_bits);
    search.cutoff = o.cutoff;

    Board b = new_game();
    GameResult res;
    auto t0 = std::chrono::steady_clock::now();

    for (;;) {
        search.depth = pick_depth(o, b);
        int dir = search.best_move(b);
        if (dir < 0) break;

        MoveOut m = apply_move(dir, b);
        if (!m.moved) break;

        res.score += m.reward;
        ++res.moves;

        if (o.headless)
            std::printf("S %llx %llu\n", (unsigned long long)m.board, (unsigned long long)res.score);

        b = spawn_tile(m.board);

        if (watch) {
            double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            char status[192];
            std::snprintf(status, sizeof(status),
                          "%smove %d   ·   depth %d   ·   %.0f pos/s%s",
                          ui::c("\033[38;5;242m"), res.moves, search.depth,
                          secs > 0 ? double(search.leaves) / secs : 0.0,
                          ui::c("\033[0m"));
            ui::draw(b, res.score, res.score, status, "solver playing   ·   ctrl-c to stop");
        }

        if (game_over(b)) break;
    }

    res.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    res.max_exponent = max_exp(b);
    res.leaves = search.leaves;

    if (o.headless)
        std::printf("GAMEOVER %llu %d %d\n", (unsigned long long)res.score,
                    res.max_exponent, res.moves);

    return res;
}

template <class Eval>
static void run_bestmove(const Eval& eval, const Options& o) {
    Search<Eval> search(eval, o.tt_bits);
    search.cutoff = o.cutoff;
    char line[64];
    while (std::fgets(line, sizeof(line), stdin)) {
        char* end = nullptr;
        Board b = std::strtoull(line, &end, 16);
        if (end == line) continue;
        search.depth = o.greedy ? 0 : (o.depth > 0 ? o.depth : pick_depth(o, b));
        int dir = search.best_move(b);
        std::printf("%c\n", dir < 0 ? '-' : DIR_CHAR[dir]);
    }
    std::fflush(stdout);
}

template <class Eval>
static void run_probe(const Eval& eval) {
    char line[64];
    while (std::fgets(line, sizeof(line), stdin)) {
        char* end = nullptr;
        Board b = std::strtoull(line, &end, 16);
        if (end == line) continue;
        std::printf("%.6f\n", eval.value(b));
    }
    std::fflush(stdout);
}

template <class Eval>
static void run_bench(const Eval& eval, const Options& o) {
    Search<Eval> search(eval, o.tt_bits);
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
}

template <class Eval>
static void run_games(const Eval& eval, const Options& o, const char* eval_name) {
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
    int hist[16] = {0};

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
        if (r.max_exponent < 16) ++hist[r.max_exponent];
        if (o.tsv) {
            std::printf("%llu\t%d\t%d\t%.2f\n", (unsigned long long)r.score,
                        r.max_exponent, r.moves, r.seconds);
            std::fflush(stdout);
        } else if (!o.quiet && !o.headless) {
            std::fprintf(stderr, "game %d/%d  score %llu  best %d\n",
                         g + 1, o.games, (unsigned long long)r.score,
                         tile_value(r.max_exponent));
        }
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
    for (int e = 15; e >= 7; --e) {
        cumulative += hist[e];
        if (cumulative == 0) continue;
        std::printf("%d:%.0f%%  ", tile_value(e), 100.0 * cumulative / double(played));
    }
    std::printf("\n\n");
}

int main(int argc, char* argv[]) {
    init_tables();
    heur::init();

    Options o;
    std::string ntuple_path = "ntuple.bin";
    std::string mlp_path;
    bool force_heuristic = false;

    for (int i = 1; i < argc; ++i) {
        auto arg = [&](const char* name) { return std::strcmp(argv[i], name) == 0; };
        if      (arg("--games")     && i + 1 < argc) o.games      = std::atoi(argv[++i]);
        else if (arg("--depth")     && i + 1 < argc) o.depth      = std::atoi(argv[++i]);
        else if (arg("--max-depth") && i + 1 < argc) o.max_depth  = std::atoi(argv[++i]);
        else if (arg("--tt-bits")   && i + 1 < argc) o.tt_bits    = std::atoi(argv[++i]);
        else if (arg("--cutoff")    && i + 1 < argc) o.cutoff     = float(std::atof(argv[++i]));
        else if (arg("--weights")   && i + 1 < argc) ntuple_path  = argv[++i];
        else if (arg("--mlp")       && i + 1 < argc) mlp_path     = argv[++i];
        else if (arg("--seed")      && i + 1 < argc) seed_rng(std::strtoull(argv[++i], nullptr, 10));
        else if (arg("--bench-moves") && i + 1 < argc) o.bench_moves = std::atoi(argv[++i]);
        else if (arg("--heuristic")) force_heuristic = true;
        else if (arg("--headless"))  { o.headless = true; o.quiet = true; }
        else if (arg("--tsv"))       { o.tsv = true; o.quiet = true; }
        else if (arg("--probe"))     { o.probe = true; o.quiet = true; }
        else if (arg("--bestmove"))  { o.bestmove = true; o.quiet = true; }
        else if (arg("--greedy"))    o.greedy = true;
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
                "  --weights FILE   n-tuple weights (default ntuple.bin)\n"
                "  --mlp FILE       use the dense MLP from train.py instead\n"
                "  --heuristic      use the hand-tuned evaluator, no network\n"
                "  --headless       emit the S/GAMEOVER training protocol\n"
                "  --tsv            one line per game: score, max exponent, moves, seconds\n"
                "  --max-seconds F  stop starting new games after F seconds, finish the current one\n"
                "  --bench          measure search throughput\n"
                "  --probe          read hex boards on stdin, print evaluator values\n"
                "  --bestmove       read hex boards on stdin, print the chosen move\n"
                "  --greedy         no search: rank moves by the evaluator alone (1 ply)\n"
                "  --seed N         seed the tile-spawn RNG\n", argv[0]);
            return 0;
        }
    }

    o.tt_bits = std::max(10, std::min(26, o.tt_bits));
    if (o.games < 1) {
        std::fprintf(stderr, "solver: --games must be >= 1\n");
        return 1;
    }

    if (force_heuristic) {
        heur::Evaluator eval;
        if (o.bestmove) run_bestmove(eval, o); else if (o.probe) run_probe(eval); else if (o.bench) run_bench(eval, o); else run_games(eval, o, "heuristic");
        return 0;
    }

    if (!mlp_path.empty()) {
        static mlp::Network net;
        std::string err;
        if (!net.load(mlp_path, &err)) {
            std::fprintf(stderr, "solver: %s\n", err.c_str());
            return 1;
        }
        MlpEvaluator eval{&net};
        std::fprintf(stderr, "solver: loaded MLP weights from %s\n", mlp_path.c_str());
        if (o.bestmove) run_bestmove(eval, o); else if (o.probe) run_probe(eval); else if (o.bench) run_bench(eval, o); else run_games(eval, o, "mlp");
        return 0;
    }

    static ntuple::Network net;
    std::string err;
    if (net.load(ntuple_path, &err)) {
        NTupleEvaluator eval{&net};
        std::fprintf(stderr, "solver: loaded n-tuple weights from %s\n", ntuple_path.c_str());
        if (o.bestmove) run_bestmove(eval, o); else if (o.probe) run_probe(eval); else if (o.bench) run_bench(eval, o); else run_games(eval, o, "n-tuple");
    } else {
        std::fprintf(stderr, "solver: %s, falling back to the heuristic evaluator\n"
                             "        train a network with:  make train && ./train --games 50000\n",
                     err.c_str());
        heur::Evaluator eval;
        if (o.bestmove) run_bestmove(eval, o); else if (o.probe) run_probe(eval); else if (o.bench) run_bench(eval, o); else run_games(eval, o, "heuristic (untrained)");
    }
    return 0;
}
