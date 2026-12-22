#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>

#include "board.h"
#include "ntuple.h"
#include "render.h"
#include "search.h"

#ifdef _WIN32
#include <conio.h>
#include <thread>
#else
#include <csignal>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>
#endif

#ifndef _WIN32
static struct termios g_orig_termios;
static bool g_raw = false;

static void disable_raw_mode() {
    if (!g_raw) return;
    tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_orig_termios);
    g_raw = false;
}

static volatile sig_atomic_t g_cursor_hidden = 0;

static void restore_and_die(int sig) {
    if (g_raw) tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_orig_termios);
    static const char show_cursor[] = "\033[?25h\n";
    static const char just_newline[] = "\n";
    ssize_t ignored = g_cursor_hidden
        ? write(STDOUT_FILENO, show_cursor, sizeof(show_cursor) - 1)
        : write(STDOUT_FILENO, just_newline, sizeof(just_newline) - 1);
    (void)ignored;
    _exit(128 + sig);
}

static void install_signal_handlers() {
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_handler = restore_and_die;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGHUP,  &sa, nullptr);
    sigaction(SIGQUIT, &sa, nullptr);
}

static void enable_raw_mode() {
    if (tcgetattr(STDIN_FILENO, &g_orig_termios) != 0) return;
    struct termios raw = g_orig_termios;
    raw.c_lflag &= ~(unsigned)(ICANON | ECHO);
    raw.c_cc[VMIN]  = 1;
    raw.c_cc[VTIME] = 0;
    if (tcsetattr(STDIN_FILENO, TCSAFLUSH, &raw) == 0) {
        g_raw = true;
        std::atexit(disable_raw_mode);
    }
}

static char read_key() {
    unsigned char ch;
    if (read(STDIN_FILENO, &ch, 1) != 1) return 'Q';
    if (ch == '\033') {
        unsigned char seq[2];
        if (read(STDIN_FILENO, &seq[0], 1) != 1) return 0;
        if (read(STDIN_FILENO, &seq[1], 1) != 1) return 0;
        if (seq[0] != '[') return 0;
        switch (seq[1]) {
            case 'A': return 'U';
            case 'B': return 'D';
            case 'C': return 'R';
            case 'D': return 'L';
            default:  return 0;
        }
    }
    switch (ch) {
        case 'w': case 'W': return 'U';
        case 's': case 'S': return 'D';
        case 'a': case 'A': return 'L';
        case 'd': case 'D': return 'R';
        case 'r': case 'R': return 'N';
        case 'u': case 'U': return 'u';
        case 'c': case 'C': return 'c';
        case 'p': case 'P': return 'p';
        case 'h': case 'H': return 'h';
        case '?':            return '?';
        case 'q': case 'Q': case 3: return 'Q';
        default: return 0;
    }
}

static int poll_key(int timeout_ms) {
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(STDIN_FILENO, &fds);
    struct timeval tv;
    tv.tv_sec  = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    int r = select(STDIN_FILENO + 1, &fds, nullptr, nullptr, &tv);
    if (r <= 0) return 0;
    return read_key();
}
#else
static void enable_raw_mode()  {}
static void disable_raw_mode() {}
static void install_signal_handlers() {}

static char read_key() {
    int ch = _getch();
    if (ch == 0 || ch == 224) {
        switch (_getch()) {
            case 72: return 'U';
            case 80: return 'D';
            case 77: return 'R';
            case 75: return 'L';
            default: return 0;
        }
    }
    switch (ch) {
        case 'w': case 'W': return 'U';
        case 's': case 'S': return 'D';
        case 'a': case 'A': return 'L';
        case 'd': case 'D': return 'R';
        case 'r': case 'R': return 'N';
        case 'u': case 'U': return 'u';
        case 'c': case 'C': return 'c';
        case 'p': case 'P': return 'p';
        case 'h': case 'H': return 'h';
        case '?':            return '?';
        case 'q': case 'Q': case 3: return 'Q';
        default: return 0;
    }
}

static int poll_key(int timeout_ms) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (_kbhit()) return read_key();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return 0;
}
#endif

static const char* KEYS =
    "wasd / arrows   ·   u undo   ·   r restart   ·   h hint   ·   "
    "p autoplay   ·   c palette   ·   ? help   ·   q quit";

static const char* const PALETTE_NAMES[] = {"classic", "mono", "ocean", "grape", "forest"};
static const int N_PALETTE_NAMES = int(sizeof(PALETTE_NAMES) / sizeof(PALETTE_NAMES[0]));

static void cycle_palette() {
    const char* cur = ui::palette_name();
    int idx = 0;
    for (int i = 0; i < N_PALETTE_NAMES; ++i)
        if (std::strcmp(PALETTE_NAMES[i], cur) == 0) { idx = i; break; }
    ui::set_palette(PALETTE_NAMES[(idx + 1) % N_PALETTE_NAMES]);
}

static std::string dead_status() {
    return std::string(ui::c("\033[38;5;203m")) + "no moves left" + ui::c("\033[0m") +
           ui::c("\033[38;5;242m") + "   ·   r to play again   ·   u to undo" + ui::c("\033[0m");
}

struct Brain {
    virtual ~Brain() = default;
    virtual int best_move_values(Board b, float* out, bool* legal) = 0;
    virtual float value(Board b) const = 0;
    virtual bool  predicts_score() const = 0;
};

template <class Eval>
struct BrainImpl : Brain {
    Search<Eval> search;
    const Eval&  ev;
    BrainImpl(const Eval& e, int tt_bits, int depth, float cutoff)
        : search(e, tt_bits), ev(e) {
        search.depth  = depth;
        search.cutoff = cutoff;
    }
    int best_move_values(Board b, float* out, bool* legal) override {
        return search.best_move_values(b, out, legal);
    }
    float value(Board b) const override { return ev.value(b); }
    bool  predicts_score() const override { return Eval::score_units; }
};

constexpr int GAME_TT_BITS = 21;

static int run_headless(bool random_moves, const std::string& moves) {
    Board b = new_game();
    uint64_t score = 0;
    size_t next = 0;
    int played = 0;

    while (!game_over(b)) {
        int dir;
        if (!moves.empty()) {
            if (next >= moves.size()) break;
            switch (moves[next++]) {
                case 'U': case 'u': dir = UP;    break;
                case 'D': case 'd': dir = DOWN;  break;
                case 'L': case 'l': dir = LEFT;  break;
                case 'R': case 'r': dir = RIGHT; break;
                default: continue;
            }
        } else if (random_moves) {
            dir = int(rand64() % 4);
        } else {
            int ch = std::getchar();
            if (ch == EOF) break;
            switch (ch) {
                case 'U': case 'u': dir = UP;    break;
                case 'D': case 'd': dir = DOWN;  break;
                case 'L': case 'l': dir = LEFT;  break;
                case 'R': case 'r': dir = RIGHT; break;
                default: continue;
            }
        }

        MoveOut m = apply_move(dir, b);
        if (!m.moved) continue;

        score += m.reward;
        ++played;
        std::printf("S %llx %llu\n", (unsigned long long)m.board, (unsigned long long)score);
        b = spawn_tile(m.board);
    }

    std::printf("GAMEOVER %llu %d %d\n", (unsigned long long)score, max_exp(b), played);
    std::fflush(stdout);
    return 0;
}

struct Options {
    bool headless      = false;
    bool random_moves   = false;
    std::string moves;

    bool have_color      = false;
    bool color_value     = false;
    std::string palette;
    bool list_palettes    = false;
    bool demo             = false;

    bool ai               = false;
    int  ai_delay_ms      = 120;

    bool  force_heuristic = false;
    std::string weights;
    int   depth            = 3;
    float cutoff           = 3e-3f;
};

static int run_interactive(const Options& o) {
    Board b = new_game();
    uint64_t score = 0, best = 0;
    int moves = 0;
    bool autoplay = o.ai;

    struct HistEntry { Board board; uint64_t score; int moves; };
    constexpr int HIST_CAP = 64;
    HistEntry hist[HIST_CAP];
    int hist_len = 0, hist_head = 0;
    auto push_history = [&](Board bd, uint64_t sc, int mv) {
        hist[hist_head] = HistEntry{bd, sc, mv};
        hist_head = (hist_head + 1) % HIST_CAP;
        if (hist_len < HIST_CAP) ++hist_len;
    };
    auto pop_history = [&]() -> bool {
        if (hist_len == 0) return false;
        hist_head = (hist_head - 1 + HIST_CAP) % HIST_CAP;
        b     = hist[hist_head].board;
        score = hist[hist_head].score;
        moves = hist[hist_head].moves;
        --hist_len;
        return true;
    };

    heur::init();
    heur::Evaluator heur_eval{};
    std::unique_ptr<ntuple::Network> net;
    bool use_ntuple = false;
    if (!o.force_heuristic && !o.weights.empty()) {
        net = std::make_unique<ntuple::Network>();
        std::string err;
        if (net->load(o.weights, &err)) {
            use_ntuple = true;
        } else {
            std::fprintf(stderr, "2048: %s: falling back to the heuristic evaluator\n", err.c_str());
            net.reset();
        }
    }
    NTupleEvaluator ntuple_eval{net.get()};

    std::unique_ptr<Brain> brain;
    if (use_ntuple)
        brain = std::make_unique<BrainImpl<NTupleEvaluator>>(ntuple_eval, GAME_TT_BITS, o.depth, o.cutoff);
    else
        brain = std::make_unique<BrainImpl<heur::Evaluator>>(heur_eval, GAME_TT_BITS, o.depth, o.cutoff);

    ui::Panel panel;
    std::string status;
    auto t0 = std::chrono::steady_clock::now();

    auto clear_hint = [&]() {
        panel.have_dirs = false;
        panel.hint_dir  = -1;
    };

    auto do_move = [&](int dir) -> bool {
        MoveOut m = apply_move(dir, b);
        if (!m.moved) return false;
        push_history(b, score, moves);
        score += m.reward;
        if (score > best) best = score;
        ++moves;
        b = spawn_tile(m.board);
        clear_hint();
        return true;
    };

    auto redraw = [&]() {
        panel.score   = score;
        panel.best    = best;
        panel.moves   = moves;
        panel.max_exp = max_exp(b);
        panel.have_eval = brain->predicts_score();
        if (panel.have_eval) panel.eval = brain->value(b);
        panel.elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        panel.mode    = autoplay ? "ai" : "";
        ui::draw(b, panel, status, KEYS);
    };

    install_signal_handlers();
    enable_raw_mode();
    ui::hide_cursor();
#ifndef _WIN32
    if (ui::color_on()) g_cursor_hidden = 1;
#endif
    ui::clear_screen();
    redraw();

    for (;;) {
        int key = autoplay ? poll_key(o.ai_delay_ms) : int(read_key());

        if (key == 0) {
            if (!autoplay) continue;

            float out[4]; bool legal[4];
            int dir = brain->best_move_values(b, out, legal);
            if (dir < 0) {
                autoplay = false;
                status = dead_status();
            } else {
                do_move(dir);
                if (game_over(b)) { autoplay = false; status = dead_status(); }
                else               status.clear();
            }
            redraw();
            continue;
        }

        switch (key) {
            case 'Q':
                goto quit;

            case 'N':
                b = new_game();
                score = 0;
                moves = 0;
                hist_len = 0;
                hist_head = 0;
                clear_hint();
                status.clear();
                t0 = std::chrono::steady_clock::now();
                redraw();
                continue;

            case 'u':
                if (pop_history()) {
                    clear_hint();
                    status.clear();
                }
                redraw();
                continue;

            case 'c':
                cycle_palette();
                redraw();
                continue;

            case 'p':
                autoplay = !autoplay;
                status.clear();
                redraw();
                continue;

            case 'h':
                panel.hint_dir  = brain->best_move_values(b, panel.dir_value, panel.dir_legal);
                panel.have_dirs = true;
                redraw();
                continue;

            case '?':
                ui::draw_help();
                while (read_key() == 0) {}
                redraw();
                continue;

            case 'U': case 'D': case 'L': case 'R':
                if (autoplay) continue;
                {
                    int dir = (key == 'U') ? UP : (key == 'D') ? DOWN : (key == 'L') ? LEFT : RIGHT;
                    if (do_move(dir))
                        status = game_over(b) ? dead_status() : std::string();
                }
                redraw();
                continue;

            default:
                continue;
        }
    }

quit:
    ui::show_cursor();
    disable_raw_mode();
    std::printf("\n");
    return 0;
}

static void print_usage(const char* argv0) {
    std::printf(
        "2048: interactive terminal game, with an expectimax hint and autoplay.\n\n"
        "usage: %s [options]\n"
        "  (no options)      play with the arrow keys or WASD\n"
        "  --headless        emit the S/GAMEOVER training protocol instead of playing\n"
        "  --random          headless: play uniformly random legal moves\n"
        "  --moves UDLR...   headless: play exactly this move sequence\n"
        "                    (with neither --random nor --moves, headless reads\n"
        "                    U/D/L/R bytes from stdin, one move per byte)\n"
        "  --seed N          fix the tile-spawn RNG, for a reproducible game\n"
        "  --no-color        plain text (also automatic when output is piped)\n"
        "  --color           keep colour even when piped\n"
        "  --palette NAME    colour scheme: classic, mono, ocean, grape, forest\n"
        "  --palettes        list the colour schemes\n"
        "  --demo            show every tile value in the current palette\n"
        "  --ai              start in autoplay: the solver plays for you\n"
        "  --ai-delay MS     milliseconds between autoplay moves (default 120)\n"
        "  --heuristic       hand-tuned evaluator for hint/autoplay, no file (default)\n"
        "  --weights FILE    n-tuple network weights for hint/autoplay; also turns\n"
        "                    on the panel's eval readout, which is the network's\n"
        "                    estimate of the score still to come from this board\n"
        "  --depth N         search depth for hint/autoplay (default 3)\n"
        "  --cutoff F        search probability cutoff for hint/autoplay (default 3e-3)\n"
        "  --help            this message\n\n"
        "in play: arrows/wasd move, u undoes one move, r restarts, h shows a hint,\n"
        "p toggles autoplay, c cycles the colour palette, ? shows the key overlay,\n"
        "q quits.\n",
        argv0);
}

int main(int argc, char* argv[]) {
    init_tables();

    Options o;

    for (int i = 1; i < argc; ++i) {
        auto arg = [&](const char* name) { return std::strcmp(argv[i], name) == 0; };
        if      (arg("--headless"))                  o.headless        = true;
        else if (arg("--random"))                     o.random_moves    = true;
        else if (arg("--moves")    && i + 1 < argc)   o.moves           = argv[++i];
        else if (arg("--seed")     && i + 1 < argc)   seed_rng(std::strtoull(argv[++i], nullptr, 10));
        else if (arg("--no-color"))                   { o.have_color = true; o.color_value = false; }
        else if (arg("--color"))                       { o.have_color = true; o.color_value = true; }
        else if (arg("--palette")  && i + 1 < argc)   o.palette         = argv[++i];
        else if (arg("--palettes"))                    o.list_palettes   = true;
        else if (arg("--demo"))                        o.demo            = true;
        else if (arg("--ai"))                          o.ai              = true;
        else if (arg("--ai-delay") && i + 1 < argc)   o.ai_delay_ms     = std::atoi(argv[++i]);
        else if (arg("--heuristic"))                   o.force_heuristic = true;
        else if (arg("--weights")  && i + 1 < argc)   o.weights         = argv[++i];
        else if (arg("--depth")    && i + 1 < argc)   o.depth           = std::atoi(argv[++i]);
        else if (arg("--cutoff")   && i + 1 < argc)   o.cutoff          = float(std::atof(argv[++i]));
        else if (arg("--help") || arg("-h")) { print_usage(argv[0]); return 0; }
    }

    if (o.ai_delay_ms < 0) o.ai_delay_ms = 0;

    if (o.have_color) ui::force_color(o.color_value);
    if (!o.palette.empty() && !ui::set_palette(o.palette.c_str())) {
        std::fprintf(stderr, "2048: unknown palette: %s (see --palettes)\n", o.palette.c_str());
        return 1;
    }
    if (o.list_palettes) { ui::list_palettes(); return 0; }
    if (o.demo)          { ui::demo(); return 0; }

    return o.headless ? run_headless(o.random_moves, o.moves) : run_interactive(o);
}
