#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "board.h"

struct Grid { int c[4][4]; };

static Grid to_grid(Board b) {
    Grid g;
    for (int r = 0; r < 4; ++r)
        for (int col = 0; col < 4; ++col)
            g.c[r][col] = tile_at(b, r * 4 + col);
    return g;
}
static Board to_board(const Grid& g) {
    Board b = 0;
    for (int r = 0; r < 4; ++r)
        for (int col = 0; col < 4; ++col)
            b = with_tile(b, r * 4 + col, g.c[r][col]);
    return b;
}

static void slide_line(int* v, uint32_t& score) {
    int packed[4] = {0,0,0,0}, n = 0;
    for (int i = 0; i < 4; ++i) if (v[i]) packed[n++] = v[i];
    int out[4] = {0,0,0,0}, k = 0;
    for (int i = 0; i < n; ) {
        if (i + 1 < n && packed[i] == packed[i+1] && packed[i] < 15) {
            out[k++] = packed[i] + 1;
            score += 1u << (packed[i] + 1);
            i += 2;
        } else out[k++] = packed[i++];
    }
    for (int i = 0; i < 4; ++i) v[i] = out[i];
}

static Board naive_move(int dir, Board b, uint32_t& score) {
    Grid g = to_grid(b);
    score = 0;
    for (int i = 0; i < 4; ++i) {
        int line[4];
        for (int j = 0; j < 4; ++j) {
            switch (dir) {
                case LEFT:  line[j] = g.c[i][j];     break;
                case RIGHT: line[j] = g.c[i][3-j];   break;
                case UP:    line[j] = g.c[j][i];     break;
                default:    line[j] = g.c[3-j][i];   break;
            }
        }
        slide_line(line, score);
        for (int j = 0; j < 4; ++j) {
            switch (dir) {
                case LEFT:  g.c[i][j]   = line[j]; break;
                case RIGHT: g.c[i][3-j] = line[j]; break;
                case UP:    g.c[j][i]   = line[j]; break;
                default:    g.c[3-j][i] = line[j]; break;
            }
        }
    }
    return to_board(g);
}

static bool naive_game_over(Board b) {
    Grid g = to_grid(b);
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            if (g.c[r][c] == 0) return false;
            if (r < 3 && g.c[r][c] == g.c[r+1][c]) return false;
            if (c < 3 && g.c[r][c] == g.c[r][c+1]) return false;
        }
    return true;
}

int main() {
    init_tables();
    seed_rng(12345);

    long long checked = 0, fails = 0;

    for (int t = 0; t < 200000; ++t) {
        Board b = rand64() & 0x7777777777777777ULL;
        Board tr = transpose(b);
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c)
                if (tile_at(tr, c * 4 + r) != tile_at(b, r * 4 + c)) {
                    if (fails++ < 5) std::printf("FAIL transpose %016llx\n", (unsigned long long)b);
                }
        if (transpose(tr) != b) { if (fails++ < 5) std::printf("FAIL transpose roundtrip\n"); }
        ++checked;
    }
    std::printf("transpose      %lld boards, %lld failures\n", checked, fails);

    long long rfail = 0;
    for (unsigned r = 0; r < 65536; ++r)
        if (reverse_row(reverse_row(uint16_t(r))) != uint16_t(r)) ++rfail;
    std::printf("reverse_row    65536 rows, %lld failures\n", rfail);

    long long mfail = 0, sfail = 0, mchecked = 0;
    for (int t = 0; t < 300000; ++t) {
        Board b = 0;
        int density = 1 + int(rand64() % 16);
        for (int i = 0; i < 16; ++i)
            if (int(rand64() % 16) < density)
                b = with_tile(b, i, 1 + int(rand64() % 15));
        for (int dir = 0; dir < 4; ++dir) {
            uint32_t ref_score = 0;
            Board ref = naive_move(dir, b, ref_score);
            MoveOut got = apply_move(dir, b);
            if (got.board != ref) {
                if (mfail++ < 3)
                    std::printf("FAIL move %s: board %016llx -> got %016llx want %016llx\n",
                                DIR_NAME[dir], (unsigned long long)b,
                                (unsigned long long)got.board, (unsigned long long)ref);
            }
            if (got.reward != ref_score) {
                if (sfail++ < 3)
                    std::printf("FAIL score %s: board %016llx -> got %u want %u\n",
                                DIR_NAME[dir], (unsigned long long)b, got.reward, ref_score);
            }
            if (got.moved != (ref != b)) std::printf("FAIL moved flag\n");
            ++mchecked;
        }
    }
    std::printf("moves          %lld cases, %lld board failures, %lld score failures\n",
                mchecked, mfail, sfail);

    long long gfail = 0, gover = 0;
    for (int t = 0; t < 500000; ++t) {
        Board b = 0;
        for (int i = 0; i < 16; ++i) {
            int e = 1 + int(rand64() % 4);
            if (int(rand64() % 20) == 0) e = 0;
            b = with_tile(b, i, e);
        }
        bool ref = naive_game_over(b);
        if (ref) ++gover;
        if (game_over(b) != ref) {
            if (gfail++ < 3) std::printf("FAIL game_over %016llx (naive says %d)\n",
                                         (unsigned long long)b, ref);
        }
    }
    std::printf("game_over      500000 boards (%lld terminal), %lld failures\n", gover, gfail);

    long long cfail = 0;
    for (int t = 0; t < 200000; ++t) {
        Board b = rand64();
        int e = 0, mx = 0; bool seen[16] = {false};
        for (int i = 0; i < 16; ++i) {
            int v = tile_at(b, i);
            if (!v) ++e; else seen[v] = true;
            if (v > mx) mx = v;
        }
        int d = 0; for (int i = 1; i < 16; ++i) if (seen[i]) ++d;
        if (count_empty(b) != e || count_distinct(b) != d || max_exp(b) != mx) ++cfail;
    }
    std::printf("queries        200000 boards, %lld failures\n", cfail);

    int twos = 0, fours = 0;
    for (int t = 0; t < 200000; ++t) {
        Board b = spawn_tile(0);
        int e = max_exp(b);
        if (e == 1) ++twos; else if (e == 2) ++fours; else std::printf("FAIL spawn exp %d\n", e);
    }
    std::printf("spawn          %.2f%% twos, %.2f%% fours (expect 90/10)\n",
                100.0 * twos / 200000, 100.0 * fours / 200000);

    long long total = fails + rfail + mfail + sfail + gfail + cfail;
    std::printf("\n%s\n", total == 0 ? "ALL CHECKS PASSED" : "FAILURES PRESENT");
    return total == 0 ? 0 : 1;
}
