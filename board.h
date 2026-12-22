#pragma once

#include <cstdint>
#include <random>

using Board = uint64_t;

enum Dir : int { UP = 0, DOWN = 1, LEFT = 2, RIGHT = 3 };
inline constexpr const char* DIR_NAME[4] = {"up", "down", "left", "right"};
inline constexpr char DIR_CHAR[4] = {'U', 'D', 'L', 'R'};

// a board is 16 exponents packed 4 bits each
inline int   tile_at(Board b, int i)          { return int((b >> (i * 4)) & 0xF); }
inline Board with_tile(Board b, int i, int e) { return (b & ~(Board(0xF) << (i * 4))) | (Board(e) << (i * 4)); }
inline int   tile_value(int e)                { return e ? 1 << e : 0; }

inline uint16_t reverse_row(uint16_t r) {
    return uint16_t((r >> 12) | ((r >> 4) & 0x00F0) | ((r << 4) & 0x0F00) | (r << 12));
}

// bit trick from nneonneo's 2048-ai
inline Board transpose(Board x) {
    Board a1 = x & 0xF0F00F0FF0F00F0FULL;
    Board a2 = x & 0x0000F0F00000F0F0ULL;
    Board a3 = x & 0x0F0F00000F0F0000ULL;
    Board a  = a1 | (a2 << 12) | (a3 >> 12);
    Board b1 = a & 0xFF00FF0000FF00FFULL;
    Board b2 = a & 0x00FF00FF00000000ULL;
    Board b3 = a & 0x00000000FF00FF00ULL;
    return b1 | (b2 >> 24) | (b3 << 24);
}

inline Board unpack_col(uint16_t row) {
    Board t = row;
    return (t | (t << 12) | (t << 24) | (t << 36)) & 0x000F000F000F000FULL;
}

namespace detail {
inline uint16_t row_left [65536];
inline uint16_t row_right[65536];
inline Board    col_up   [65536];
inline Board    col_down [65536];
inline uint32_t row_score[65536];
}

// every possible row is solved once here
inline void init_tables() {
    static bool done = false;
    if (done) return;
    done = true;

    for (unsigned row = 0; row < 65536; ++row) {
        int t[4];
        for (int i = 0; i < 4; ++i) t[i] = int((row >> (i * 4)) & 0xF);

        int packed[4] = {0, 0, 0, 0}, n = 0;
        for (int i = 0; i < 4; ++i)
            if (t[i]) packed[n++] = t[i];

        int out[4] = {0, 0, 0, 0}, k = 0;
        uint32_t score = 0;
        for (int i = 0; i < n;) {
            if (i + 1 < n && packed[i] == packed[i + 1] && packed[i] < 15) {
                out[k++] = packed[i] + 1;
                score += 1u << (packed[i] + 1);
                i += 2;
            } else {
                out[k++] = packed[i];
                i += 1;
            }
        }

        uint16_t res = 0;
        for (int i = 0; i < 4; ++i) res |= uint16_t(out[i]) << (i * 4);

        uint16_t rrow = reverse_row(uint16_t(row));
        detail::row_left [row]  = res;
        detail::row_right[rrow] = reverse_row(res);
        detail::row_score[row]  = score;
        detail::col_up   [row]  = unpack_col(res);
        detail::col_down [rrow] = unpack_col(reverse_row(res));
    }
}

struct MoveOut {
    Board    board;
    uint32_t reward;
    bool     moved;
};

inline Board slide_left(Board b) {
    return  Board(detail::row_left[(b >>  0) & 0xFFFF])
         | (Board(detail::row_left[(b >> 16) & 0xFFFF]) << 16)
         | (Board(detail::row_left[(b >> 32) & 0xFFFF]) << 32)
         | (Board(detail::row_left[(b >> 48) & 0xFFFF]) << 48);
}

inline Board slide_right(Board b) {
    return  Board(detail::row_right[(b >>  0) & 0xFFFF])
         | (Board(detail::row_right[(b >> 16) & 0xFFFF]) << 16)
         | (Board(detail::row_right[(b >> 32) & 0xFFFF]) << 32)
         | (Board(detail::row_right[(b >> 48) & 0xFFFF]) << 48);
}

// takes an already transposed board
inline Board slide_up_t(Board t) {
    return  (detail::col_up[(t >>  0) & 0xFFFF] <<  0)
         |  (detail::col_up[(t >> 16) & 0xFFFF] <<  4)
         |  (detail::col_up[(t >> 32) & 0xFFFF] <<  8)
         |  (detail::col_up[(t >> 48) & 0xFFFF] << 12);
}

inline Board slide_down_t(Board t) {
    return  (detail::col_down[(t >>  0) & 0xFFFF] <<  0)
         |  (detail::col_down[(t >> 16) & 0xFFFF] <<  4)
         |  (detail::col_down[(t >> 32) & 0xFFFF] <<  8)
         |  (detail::col_down[(t >> 48) & 0xFFFF] << 12);
}

inline uint32_t rows_score(Board b, bool flip) {
    uint32_t s = 0;
    for (int r = 0; r < 4; ++r) {
        uint16_t row = uint16_t((b >> (r * 16)) & 0xFFFF);
        s += detail::row_score[flip ? reverse_row(row) : row];
    }
    return s;
}

inline MoveOut apply_move(int dir, Board b) {
    Board nb;
    uint32_t reward;
    switch (dir) {
        case UP:    { Board t = transpose(b); nb = slide_up_t(t);   reward = rows_score(t, false); break; }
        case DOWN:  { Board t = transpose(b); nb = slide_down_t(t); reward = rows_score(t, true);  break; }
        case LEFT:  {                         nb = slide_left(b);   reward = rows_score(b, false); break; }
        default:    {                         nb = slide_right(b);  reward = rows_score(b, true);  break; }
    }
    return {nb, reward, nb != b};
}

inline Board empty_mask(Board b) {
    Board t = b | (b >> 1);
    t |= t >> 2;
    return ~t & 0x1111111111111111ULL;
}

inline int count_empty(Board b) {
    return __builtin_popcountll(empty_mask(b));
}

inline int board_popcount(Board m) { return __builtin_popcountll(m); }
inline int board_ctz(Board m)      { return __builtin_ctzll(m); }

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
    for (int i = 0; i < 16; ++i) {
        int e = tile_at(b, i);
        if (e > mx) mx = e;
    }
    return mx;
}

inline bool game_over(Board b) {
    return count_empty(b) == 0 && slide_left(b) == b && slide_up_t(transpose(b)) == b;
}

inline std::mt19937_64& rng() {
    static thread_local std::mt19937_64 g(std::random_device{}());
    return g;
}

inline void     seed_rng(uint64_t s) { rng().seed(s); }
inline uint64_t rand64()             { return rng()(); }

// avoids a divide on every spawn
inline uint64_t mod_small(uint64_t r, int n) {
    switch (n) {
        case 1:  return 0;
        case 2:  return r % 2;
        case 3:  return r % 3;
        case 4:  return r % 4;
        case 5:  return r % 5;
        case 6:  return r % 6;
        case 7:  return r % 7;
        case 8:  return r % 8;
        case 9:  return r % 9;
        case 10: return r % 10;
        case 11: return r % 11;
        case 12: return r % 12;
        case 13: return r % 13;
        case 14: return r % 14;
        case 15: return r % 15;
        default: return r % 16;
    }
}

inline Board spawn_tile(Board b) {
    Board em = empty_mask(b);
    int n = __builtin_popcountll(em);
    if (!n) return b;
    uint64_t r = rand64();
    uint64_t k = mod_small(r, n);
    while (k--) em &= em - 1;
    int shift = __builtin_ctzll(em);
    return b | (Board(((r >> 32) % 10 == 0) ? 2 : 1) << shift);
}

inline Board new_game() { return spawn_tile(spawn_tile(0)); }
