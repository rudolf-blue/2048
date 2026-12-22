#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "board_cfg.h"

#ifdef _WIN32
#include <io.h>
#define ISATTY _isatty
#define FILENO _fileno
#else
#include <unistd.h>
#define ISATTY isatty
#define FILENO fileno
#endif

namespace ui {

namespace detail {
inline int& force_state() { static int v = -1; return v; }
}

inline void force_color(bool on) { detail::force_state() = on ? 1 : 0; }

inline bool color_on() {
    int forced = detail::force_state();
    if (forced >= 0) return forced != 0;
    static const bool on = [] {
        if (std::getenv("NO_COLOR")) return false;
        const char* term = std::getenv("TERM");
        if (term && std::string(term) == "dumb") return false;
        return ISATTY(FILENO(stdout)) != 0;
    }();
    return on;
}

inline const char* c(const char* seq) { return color_on() ? seq : ""; }

#define UI_RESET  c("\033[0m")
#define UI_DIM    c("\033[38;5;242m")
#define UI_FAINT  c("\033[38;5;238m")
#define UI_LABEL  c("\033[38;5;245m")
#define UI_VALUE  c("\033[1;38;5;252m")

struct Palette {
    const char* name;
    const char* desc;
    unsigned char bg[16];
    unsigned char fg[16];
};

namespace detail {
inline constexpr Palette PALETTES[] = {
    {"classic", "warm grey through amber to violet",
     {236, 250, 223, 215, 209, 203, 196, 227, 226, 220, 214, 208,  99,  63,  33,  27},
     {236, 235, 235, 235, 235, 231, 231, 235, 235, 235, 235, 231, 231, 231, 231, 231}},
    {"mono",    "greyscale, monotonic: prints and reads anywhere",
     {232, 255, 253, 252, 250, 249, 247, 246, 244, 243, 241, 240, 239, 238, 237, 236},
     {232, 232, 232, 232, 232, 232, 232, 232, 232, 255, 255, 255, 255, 255, 255, 255}},
    {"ocean",   "teal shallows to deep blue",
     {235, 195, 159, 158, 122, 121,  85,  80,  74,  68,  62,  56,  55,  54,  53,  17},
     {235, 235, 235, 235, 235, 235, 235, 235, 231, 231, 231, 231, 231, 231, 231, 231}},
    {"grape",   "pale rose to deep purple",
     {235, 225, 224, 218, 217, 211, 205, 199, 163, 127, 126, 125,  91,  90,  55,  54},
     {235, 235, 235, 235, 235, 235, 235, 231, 231, 231, 231, 231, 231, 231, 231, 231}},
    {"forest",  "pale moss down to pine",
     {234, 194, 157, 121, 120,  84,  83,  46,  41,  40,  35,  34,  29,  28,  23,  22},
     {234, 232, 232, 232, 232, 232, 232, 232, 232, 232, 255, 255, 255, 255, 255, 255}},
};
inline constexpr int N_PALETTES = int(sizeof(PALETTES) / sizeof(PALETTES[0]));
inline const Palette* g_palette = &PALETTES[0];
}

inline bool set_palette(const char* name) {
    for (int i = 0; i < detail::N_PALETTES; ++i)
        if (std::strcmp(detail::PALETTES[i].name, name) == 0) {
            detail::g_palette = &detail::PALETTES[i];
            return true;
        }
    return false;
}

inline const char* palette_name() { return detail::g_palette->name; }

inline void list_palettes() {
    for (int i = 0; i < detail::N_PALETTES; ++i)
        std::printf("  %-9s %s\n", detail::PALETTES[i].name, detail::PALETTES[i].desc);
}

inline const char* tile_paint(int e) {
    static char buf[32];
    if (!color_on()) return "";
    std::snprintf(buf, sizeof(buf), "\033[48;5;%dm\033[38;5;%dm",
                  detail::g_palette->bg[e < 16 ? e : 15], detail::g_palette->fg[e < 16 ? e : 15]);
    return buf;
}

constexpr int TILE_H = 3;
constexpr int TILE_W = 2 * TILE_H;

inline std::string group(uint64_t n) {
    std::string s = std::to_string(n), out;
    int lead = int(s.size()) % 3;
    for (int i = 0; i < int(s.size()); ++i) {
        if (i && (i - lead) % 3 == 0) out += ',';
        out += s[i];
    }
    return out;
}

inline std::string format_elapsed(double secs) {
    long total = long(secs + 0.5);
    long h = total / 3600, m = (total % 3600) / 60, s = total % 60;
    char buf[32];
    if (h) std::snprintf(buf, sizeof(buf), "%ld:%02ld:%02ld", h, m, s);
    else   std::snprintf(buf, sizeof(buf), "%ld:%02ld", m, s);
    return buf;
}

inline void clear_screen() { if (color_on()) std::fputs("\033[2J\033[3J\033[H", stdout); }
inline void hide_cursor()  { if (color_on()) std::fputs("\033[?25l", stdout); }
inline void show_cursor()  { if (color_on()) std::fputs("\033[?25h", stdout); }

inline void line_end() { std::fputs(color_on() ? "\033[K\n" : "\n", stdout); }

inline void stat(const char* label, const std::string& value, int pad) {
    std::printf("%s%s%s %s%*s%s", UI_LABEL, label, UI_RESET, UI_VALUE, pad, value.c_str(), UI_RESET);
}

inline std::string dir_segment(int d, float value, bool legal, bool best) {
    std::string s;
    if (legal) {
        char num[16];
        std::snprintf(num, sizeof(num), "%.1f", value);
        s += UI_LABEL;
        s += DIR_NAME[d];
        s += ' ';
        s += UI_VALUE;
        s += num;
        s += UI_RESET;
        if (best) {
            s += ' ';
            s += c("\033[1;38;5;222m");
            s += '*';
            s += UI_RESET;
        }
    } else {
        s += c("\033[9m");
        s += UI_FAINT;
        s += DIR_NAME[d];
        s += " --";
        s += UI_RESET;
    }
    return s;
}

struct Panel {
    uint64_t score = 0, best = 0;
    int      moves = 0;
    int      max_exp = 0;
    double   elapsed = 0.0;
    const char* mode = "";
    bool     have_eval = false;  float eval = 0.0f;
    bool     have_dirs = false;  float dir_value[4] = {0,0,0,0};
                                 bool  dir_legal[4] = {false,false,false,false};
    int      hint_dir = -1;
};

inline void draw(Board b, const Panel& p, const std::string& status,
                 const std::string& keys) {
    std::fputs(c("\033[H"), stdout);

    std::printf("  %s2048%s", UI_VALUE, UI_RESET);
    if (p.mode[0]) std::printf("  %s[%s]%s", UI_DIM, p.mode, UI_RESET);
    line_end();
    line_end();

    std::fputs("  ", stdout);
    stat("score", group(p.score), 9);
    std::fputs("  ", stdout);
    stat("best", group(p.best), 9);
    std::fputs("  ", stdout);
    stat("moves", std::to_string(p.moves), 5);
    std::fputs("  ", stdout);
    stat("max", std::to_string(tile_value(p.max_exp)), 6);
    std::fputs("  ", stdout);
    stat("time", format_elapsed(p.elapsed), 7);
    line_end();
    line_end();

    for (int r = 0; r < 4; ++r) {
        for (int line = 0; line < TILE_H; ++line) {
            std::fputs("  ", stdout);
            for (int col = 0; col < 4; ++col) {
                int e = tile_at(b, r * 4 + col);
                std::fputs(tile_paint(e), stdout);
                if (line == TILE_H / 2 && e != 0) {
                    char num[8];
                    std::snprintf(num, sizeof(num), "%d", tile_value(e));
                    int len  = int(std::strlen(num));
                    int left = (TILE_W - len) / 2;
                    std::printf("%*s%s%*s", left, "", num, TILE_W - len - left, "");
                } else {
                    std::printf("%*s", TILE_W, "");
                }
                std::fputs(UI_RESET, stdout);
                if (col < 3) std::fputc(' ', stdout);
            }
            line_end();
        }
        if (r < 3) line_end();
    }
    line_end();

    if (p.have_eval || p.have_dirs || (p.hint_dir >= 0 && p.hint_dir < 4)) {
        std::fputs("  ", stdout);
        if (p.have_eval) {
            char ev[32];
            std::snprintf(ev, sizeof(ev), "%.0f", double(p.eval));
            stat("eval", ev, 8);
            std::fputs("   ", stdout);
        }
        if (p.have_dirs) {
            int best = -1;
            for (int d = 0; d < 4; ++d)
                if (p.dir_legal[d] && (best < 0 || p.dir_value[d] > p.dir_value[best])) best = d;
            for (int d = 0; d < 4; ++d) {
                std::fputs(dir_segment(d, p.dir_value[d], p.dir_legal[d], d == best).c_str(), stdout);
                if (d < 3) std::fputc(' ', stdout);
            }
        } else if (p.hint_dir >= 0 && p.hint_dir < 4) {
            stat("hint", DIR_NAME[p.hint_dir], 5);
        }
    }
    line_end();

    std::printf("  %s", status.c_str());
    line_end();
    std::printf("  %s%s%s", UI_DIM, keys.c_str(), UI_RESET);
    line_end();

    if (color_on()) std::fputs("\033[J", stdout);
    std::fflush(stdout);
}

inline void demo() {
    Board b = 0;
    for (int i = 0; i < 15; ++i) b = with_tile(b, i, i + 1);

    Panel p;
    p.max_exp = 15;
    clear_screen();
    draw(b, p, detail::g_palette->desc, "every tile value in the current palette");
    std::fputc('\n', stdout);
}

inline void draw_help() {
    std::fputs(c("\033[H"), stdout);

    line_end();
    std::printf("  %s2048 -- help%s", UI_VALUE, UI_RESET);
    line_end();
    line_end();

    auto row = [](const char* keys, const char* what) {
        std::printf("  %s%-10s%s%s%s%s", UI_LABEL, keys, UI_RESET, UI_DIM, what, UI_RESET);
        line_end();
    };
    row("arrows",  "move");
    row("wasd",    "move");
    row("u",       "undo the last move");
    row("r",       "restart");
    row("h",       "hint: run the search on this board");
    row("p",       "autoplay on/off");
    row("c",       "next colour palette");
    row("?",       "toggle this help");
    row("q",       "quit");

    line_end();
    std::printf("  %spress any key to return%s", UI_FAINT, UI_RESET);
    line_end();

    if (color_on()) std::fputs("\033[J", stdout);
    std::fflush(stdout);
}

#undef UI_RESET
#undef UI_DIM
#undef UI_FAINT
#undef UI_LABEL
#undef UI_VALUE

}
