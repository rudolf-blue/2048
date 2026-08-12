#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

#include "board.h"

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

inline bool color_on() {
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

inline const char* tile_color(int e) {
    switch (e) {
        case 0:            return c("\033[38;5;236m");
        case 1: case 2:    return c("\033[38;5;244m");
        case 3: case 4:    return c("\033[38;5;250m");
        case 5: case 6:    return c("\033[38;5;179m");
        case 7: case 8:    return c("\033[38;5;215m");
        case 9: case 10:   return c("\033[38;5;209m");
        case 11:           return c("\033[1;38;5;203m");
        default:           return c("\033[1;38;5;212m");
    }
}

inline std::string group(uint64_t n) {
    std::string s = std::to_string(n), out;
    int lead = int(s.size()) % 3;
    for (int i = 0; i < int(s.size()); ++i) {
        if (i && (i - lead) % 3 == 0) out += ',';
        out += s[i];
    }
    return out;
}

inline void clear_screen() { std::fputs("\033[2J\033[3J\033[H", stdout); }
inline void hide_cursor()  { if (color_on()) std::fputs("\033[?25l", stdout); }
inline void show_cursor()  { if (color_on()) std::fputs("\033[?25h", stdout); }

inline void line_end() { std::fputs(color_on() ? "\033[K\n" : "\n", stdout); }

inline void stat(const char* label, const std::string& value, int pad) {
    std::printf("%s%s%s %s%*s%s", UI_LABEL, label, UI_RESET, UI_VALUE, pad, value.c_str(), UI_RESET);
}

inline void draw(Board b, uint64_t score, uint64_t best,
                 const std::string& status, const std::string& keys) {
    std::fputs("\033[H", stdout);

    line_end();
    std::printf("  %s2048%s", UI_VALUE, UI_RESET);
    line_end();
    line_end();

    std::fputs("  ", stdout);
    stat("score", group(score), 9);
    std::fputs("   ", stdout);
    stat("best", group(best), 9);
    line_end();
    line_end();

    for (int r = 0; r < 4; ++r) {
        std::fputs("  ", stdout);
        for (int col = 0; col < 4; ++col) {
            int e = tile_at(b, r * 4 + col);
            if (e == 0)
                std::printf("%s      ·%s", tile_color(0), UI_RESET);
            else
                std::printf("%s%7d%s", tile_color(e), tile_value(e), UI_RESET);
        }
        line_end();
    }

    line_end();
    std::printf("  %s%s%s", UI_DIM, keys.c_str(), UI_RESET);
    line_end();
    std::printf("  %s", status.c_str());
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
