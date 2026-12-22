#pragma once
#ifdef TILE16
#include "board16.h"
#else
#include "board.h"
#endif

// halves the tiles above the biggest gap so the net sees a familiar board
inline Board downgrade(Board b, int min_exp, bool low = false) {
    int mx = max_exp(b);
    if (mx < min_exp) return b;
    unsigned seen = 0;
    for (int i = 0; i < 16; ++i) seen |= 1u << tile_at(b, i);
    int m = mx - 1;
    while (m > 0 && (seen >> m & 1)) --m;
    if (low) for (m = 1; m < mx && (seen >> m & 1); ++m) {}
    if (m == 0 || m >= mx) return b;
    for (int i = 0; i < 16; ++i) { int e = tile_at(b, i); if (e > m) b = with_tile(b, i, e - 1); }
    return b;
}
