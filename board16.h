#pragma once

#include <cstdint>
#include <random>

using Board = unsigned __int128;

enum Dir : int { UP = 0, DOWN = 1, LEFT = 2, RIGHT = 3 };
inline constexpr const char* DIR_NAME[4] = {"up", "down", "left", "right"};
inline constexpr char DIR_CHAR[4] = {'U', 'D', 'L', 'R'};

// 5 bits per cell so 65536 fits
inline constexpr int   CELL_BITS = 5;
inline constexpr int   CELL_MASK = 0x1F;
inline constexpr int   MAX_EXP   = 16;
inline constexpr int   ROW_ENTRIES = 1 << 20;

inline int   tile_at(Board b, int i)          { return int((b >> (i * CELL_BITS)) & CELL_MASK); }
inline Board with_tile(Board b, int i, int e) { return (b & ~(Board(CELL_MASK) << (i * CELL_BITS))) | (Board(unsigned(e)) << (i * CELL_BITS)); }
inline int   tile_value(int e)                { return e ? 1 << e : 0; }

inline uint32_t reverse_row(uint32_t r) {
    return ((r >> 15) & 0x1F)
         | (((r >> 10) & 0x1F) << 5)
         | (((r >>  5) & 0x1F) << 10)
         | (( r        & 0x1F) << 15);
}

namespace detail {
inline uint32_t* row_left  = nullptr;
inline uint32_t* row_right = nullptr;
inline uint32_t* row_score = nullptr;
}

// same tables as board.h but 2^20 rows
inline void init_tables() {
    static bool done = false;
    if (done) return;
    done = true;

    detail::row_left  = new uint32_t[ROW_ENTRIES];
    detail::row_right = new uint32_t[ROW_ENTRIES];
    detail::row_score = new uint32_t[ROW_ENTRIES];

    for (uint32_t row = 0; row < uint32_t(ROW_ENTRIES); ++row) {
        int t[4];
        for (int i = 0; i < 4; ++i) t[i] = int((row >> (i * CELL_BITS)) & CELL_MASK);

        int packed[4] = {0, 0, 0, 0}, n = 0;
        for (int i = 0; i < 4; ++i)
            if (t[i]) packed[n++] = t[i];

        int out[4] = {0, 0, 0, 0}, k = 0;
        uint32_t score = 0;
        for (int i = 0; i < n;) {
            if (i + 1 < n && packed[i] == packed[i + 1] && packed[i] < MAX_EXP) {
                out[k++] = packed[i] + 1;
                score += 1u << (packed[i] + 1);
                i += 2;
            } else {
                out[k++] = packed[i];
                i += 1;
            }
        }

        uint32_t res = 0;
        for (int i = 0; i < 4; ++i) res |= uint32_t(out[i]) << (i * CELL_BITS);

        detail::row_left [row]              = res;
        detail::row_right[reverse_row(row)] = reverse_row(res);
        detail::row_score[row]              = score;
    }
}

struct MoveOut {
    Board    board;
    uint32_t reward;
    bool     moved;
};

inline Board slide_left(Board b) {
    Board out = 0;
    for (int r = 0; r < 4; ++r) {
        uint32_t row = uint32_t((b >> (r * 20)) & 0xFFFFF);
        out |= Board(detail::row_left[row]) << (r * 20);
    }
    return out;
}
inline Board slide_right(Board b) {
    Board out = 0;
    for (int r = 0; r < 4; ++r) {
        uint32_t row = uint32_t((b >> (r * 20)) & 0xFFFFF);
        out |= Board(detail::row_right[row]) << (r * 20);
    }
    return out;
}

inline Board slide_vertical(Board b, bool down) {
    Board out = 0;
    for (int c = 0; c < 4; ++c) {
        uint32_t col = 0;
        for (int k = 0; k < 4; ++k) col |= uint32_t(tile_at(b, 4 * k + c)) << (k * CELL_BITS);
        uint32_t res = down ? detail::row_right[col] : detail::row_left[col];
        for (int k = 0; k < 4; ++k)
            out |= Board((res >> (k * CELL_BITS)) & CELL_MASK) << ((4 * k + c) * CELL_BITS);
    }
    return out;
}

inline uint32_t rows_score(Board b, bool flip) {
    uint32_t s = 0;
    for (int r = 0; r < 4; ++r) {
        uint32_t row = uint32_t((b >> (r * 20)) & 0xFFFFF);
        s += detail::row_score[flip ? reverse_row(row) : row];
    }
    return s;
}
inline uint32_t cols_score(Board b, bool flip) {
    uint32_t s = 0;
    for (int c = 0; c < 4; ++c) {
        uint32_t col = 0;
        for (int k = 0; k < 4; ++k) col |= uint32_t(tile_at(b, 4 * k + c)) << (k * CELL_BITS);
        s += detail::row_score[flip ? reverse_row(col) : col];
    }
    return s;
}

inline MoveOut apply_move(int dir, Board b) {
    Board nb;
    uint32_t reward;
    switch (dir) {
        case UP:    nb = slide_vertical(b, false); reward = cols_score(b, false); break;
        case DOWN:  nb = slide_vertical(b, true);  reward = cols_score(b, true);  break;
        case LEFT:  nb = slide_left(b);            reward = rows_score(b, false); break;
        default:    nb = slide_right(b);           reward = rows_score(b, true);  break;
    }
    return {nb, reward, nb != b};
}

inline Board transpose(Board b) {
    Board out = 0;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c)
            out = with_tile(out, 4 * c + r, tile_at(b, 4 * r + c));
    return out;
}

inline Board empty_mask(Board b) {
    Board m = 0;
    for (int i = 0; i < 16; ++i) if (tile_at(b, i) == 0) m |= Board(1) << (i * CELL_BITS);
    return m;
}

inline int board_popcount(Board m) {
    return __builtin_popcountll(uint64_t(m)) + __builtin_popcountll(uint64_t(m >> 64));
}
inline int board_ctz(Board m) {
    return uint64_t(m) ? __builtin_ctzll(uint64_t(m)) : 64 + __builtin_ctzll(uint64_t(m >> 64));
}

inline int count_empty(Board b) {
    int n = 0;
    for (int i = 0; i < 16; ++i) if (tile_at(b, i) == 0) ++n;
    return n;
}

inline int count_distinct(Board b) {
    uint32_t seen = 0;
    for (int i = 0; i < 16; ++i) seen |= 1u << tile_at(b, i);
    seen >>= 1;
    int n = 0;
    for (; seen; seen >>= 1) n += int(seen & 1);
    return n;
}

inline int max_exp(Board b) {
    int mx = 0;
    for (int i = 0; i < 16; ++i) { int e = tile_at(b, i); if (e > mx) mx = e; }
    return mx;
}

inline bool game_over(Board b) {
    if (count_empty(b) > 0) return false;
    for (int d = 0; d < 4; ++d) if (apply_move(d, b).moved) return false;
    return true;
}

inline std::mt19937_64& rng() {
    static thread_local std::mt19937_64 g(std::random_device{}());
    return g;
}
inline void     seed_rng(uint64_t s) { rng().seed(s); }
inline uint64_t rand64()             { return rng()(); }

inline uint64_t mod_small(uint64_t r, int n) {
    switch (n) {
        case 1: return 0; case 2: return r % 2; case 3: return r % 3; case 4: return r % 4;
        case 5: return r % 5; case 6: return r % 6; case 7: return r % 7; case 8: return r % 8;
        case 9: return r % 9; case 10: return r % 10; case 11: return r % 11; case 12: return r % 12;
        case 13: return r % 13; case 14: return r % 14; case 15: return r % 15; default: return r % 16;
    }
}

inline Board spawn_tile(Board b) {
    int empties[16], n = 0;
    for (int i = 0; i < 16; ++i) if (tile_at(b, i) == 0) empties[n++] = i;
    if (!n) return b;
    uint64_t r = rand64();
    int cell = empties[mod_small(r, n)];
    int e = ((r >> 32) % 10 == 0) ? 2 : 1;
    return b | (Board(unsigned(e)) << (cell * CELL_BITS));
}

inline Board new_game() { return spawn_tile(spawn_tile(0)); }
