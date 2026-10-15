#define TILE16
#include <cstdio>
#include "board_cfg.h"
#include "search.h"

static int fails = 0;
#define CHECK(c, ...) do { if (c) std::printf("  ok   " __VA_ARGS__); \
    else { std::printf("  FAIL " __VA_ARGS__); ++fails; } std::printf("\n"); } while (0)

struct Probe {
    static constexpr bool score_units = true;
    mutable int bad = 0, seen = 0;
    float value(Board b) const {
        ++seen;
        for (int i = 0; i < 16; ++i) if (tile_at(b, i) > MAX_EXP) ++bad;
        if (b >> (16 * CELL_BITS)) ++bad;
        return 0.0f;
    }
};

int main() {
    init_tables();

    std::printf("1. a spawn fills exactly one empty cell\n");
    Board b = with_tile(with_tile(0, 0, 15), 1, 15);
    Board em = empty_mask(b);
    CHECK(board_popcount(em) == 14, "14 empty cells marked");
    int placed = 0;
    for (Board m = em; m; m &= m - 1) {
        Board c = b | (Board(2) << board_ctz(m));
        int filled = 0;
        for (int i = 0; i < 16; ++i) filled += tile_at(c, i) != 0;
        placed += filled == 3;
    }
    CHECK(placed == 14, "every spawn adds one tile and touches no neighbour");
    CHECK(board_ctz(Board(1) << 75) == 75, "ctz reads the top word");

    std::printf("2. the search takes the merge into 65536\n");
    Probe p;
    CHECK(max_exp(apply_move(2, b).board) == 16 && apply_move(2, b).reward == 65536, "left makes 65536");
    for (int depth = 1; depth <= 3; ++depth) {
        Search<Probe> s(p, 16);
        s.depth = depth; s.cutoff = 0.0f;
        float v[4] = {0}; bool legal[4];
        int dir = s.best_move_values(b, v, legal);
        CHECK(v[2] >= 65536 && v[3] >= 65536 && v[dir] >= 65536, "depth %d values the merge (%.0f)", depth, v[2]);
    }
    CHECK(p.bad == 0 && p.seen > 0, "no evaluated board had a stray bit (%d boards)", p.seen);

    std::printf("3. a 65536 survives a move and is not read as 0\n");
    Board g = with_tile(with_tile(0, 5, 16), 10, 1);
    CHECK(max_exp(apply_move(2, g).board) == 16, "65536 kept by a slide");

    std::printf("\n%s\n", fails ? "FAILED" : "all passed");
    return fails != 0;
}
