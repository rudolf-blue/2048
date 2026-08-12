#include <cstring>
#include <string>

#include "board.h"
#include "render.h"

#ifdef _WIN32
#include <conio.h>
#else
#include <csignal>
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

static void restore_and_die(int sig) {
    if (g_raw) tcsetattr(STDIN_FILENO, TCSAFLUSH, &g_orig_termios);
    static const char show_cursor[] = "\033[?25h\n";
    ssize_t ignored = write(STDOUT_FILENO, show_cursor, sizeof(show_cursor) - 1);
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
        case 'w': case 'W': case 'k': return 'U';
        case 's': case 'S': case 'j': return 'D';
        case 'a': case 'A': case 'h': return 'L';
        case 'd': case 'D': case 'l': return 'R';
        case 'r': case 'R': return 'N';
        case 'q': case 'Q': case 3: return 'Q';
        default: return 0;
    }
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
        case 'w': case 'W': case 'k': return 'U';
        case 's': case 'S': case 'j': return 'D';
        case 'a': case 'A': case 'h': return 'L';
        case 'd': case 'D': case 'l': return 'R';
        case 'r': case 'R': return 'N';
        case 'q': case 'Q': case 3: return 'Q';
        default: return 0;
    }
}
#endif

static const char* KEYS = "wasd / arrows   ·   r reset   ·   q quit";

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

static int run_interactive() {
    Board b = new_game();
    uint64_t score = 0, best = 0;
    std::string status;

    install_signal_handlers();
    enable_raw_mode();
    ui::hide_cursor();
    ui::clear_screen();
    ui::draw(b, score, best, status, KEYS);

    for (;;) {
        char key = read_key();
        if (key == 0) continue;
        if (key == 'Q') break;

        if (key == 'N') {
            b = new_game();
            score = 0;
            status.clear();
            ui::draw(b, score, best, status, KEYS);
            continue;
        }

        int dir = (key == 'U') ? UP : (key == 'D') ? DOWN : (key == 'L') ? LEFT : RIGHT;
        MoveOut m = apply_move(dir, b);
        if (!m.moved) continue;

        score += m.reward;
        if (score > best) best = score;
        b = spawn_tile(m.board);

        if (game_over(b))
            status = std::string(ui::c("\033[38;5;203m")) + "no moves left" +
                     ui::c("\033[0m") + ui::c("\033[38;5;242m") + "   ·   r to play again" +
                     ui::c("\033[0m");
        else
            status.clear();

        ui::draw(b, score, best, status, KEYS);
    }

    ui::show_cursor();
    disable_raw_mode();
    std::printf("\n");
    return 0;
}

int main(int argc, char* argv[]) {
    init_tables();

    bool headless = false, random_moves = false;
    std::string moves;

    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--headless")) headless = true;
        else if (!std::strcmp(argv[i], "--random")) random_moves = true;
        else if (!std::strcmp(argv[i], "--moves") && i + 1 < argc) moves = argv[++i];
        else if (!std::strcmp(argv[i], "--seed") && i + 1 < argc) seed_rng(std::strtoull(argv[++i], nullptr, 10));
        else if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
            std::printf("usage: %s [--headless [--random | --moves UDLR...]] [--seed N]\n", argv[0]);
            return 0;
        }
    }

    return headless ? run_headless(random_moves, moves) : run_interactive();
}
