#pragma once

#include <cstdio>
#include <string>
#include <vector>

#include "board.h"

namespace mlp {

constexpr int L0 = 256, L1 = 256, L2 = 128, L3 = 64;

constexpr float TARGET_SCALE = 10000.0f;

struct Network {
    std::vector<float> emb;
    std::vector<float> b1, w2, b2, w3, b3, w4;
    float b4 = 0.0f;
    bool trained = false;

    bool load(const std::string& path, std::string* err = nullptr) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) {
            if (err) *err = "cannot open " + path;
            return false;
        }
        auto rd = [&](std::vector<float>& v, size_t n) {
            v.resize(n);
            return std::fread(v.data(), sizeof(float), n, f) == n;
        };

        std::vector<float> w1;
        bool ok = rd(w1, size_t(L1) * L0) && rd(b1, L1)
               && rd(w2, size_t(L2) * L1) && rd(b2, L2)
               && rd(w3, size_t(L3) * L2) && rd(b3, L3)
               && rd(w4, L3);
        ok = ok && std::fread(&b4, sizeof(float), 1, f) == 1;
        std::fclose(f);
        if (!ok) {
            if (err) *err = path + " is truncated or has an unexpected layout";
            return false;
        }

        emb.resize(size_t(L0) * L1);
        for (int j = 0; j < L1; ++j)
            for (int i = 0; i < L0; ++i)
                emb[size_t(i) * L1 + j] = w1[size_t(j) * L0 + i];

        trained = true;
        return true;
    }

    float value(Board b) const {
        float x1[L1];
        for (int j = 0; j < L1; ++j) x1[j] = b1[j];

        for (int cell = 0; cell < 16; ++cell) {
            const float* row = &emb[(size_t(cell) * 16 + size_t(tile_at(b, cell))) * L1];
            for (int j = 0; j < L1; ++j) x1[j] += row[j];
        }
        for (int j = 0; j < L1; ++j) if (x1[j] < 0) x1[j] = 0;

        float x2[L2];
        for (int j = 0; j < L2; ++j) {
            const float* row = &w2[size_t(j) * L1];
            float s = b2[j];
            for (int i = 0; i < L1; ++i) s += row[i] * x1[i];
            x2[j] = s > 0 ? s : 0;
        }

        float x3[L3];
        for (int j = 0; j < L3; ++j) {
            const float* row = &w3[size_t(j) * L2];
            float s = b3[j];
            for (int i = 0; i < L2; ++i) s += row[i] * x2[i];
            x3[j] = s > 0 ? s : 0;
        }

        float out = b4;
        for (int i = 0; i < L3; ++i) out += w4[i] * x3[i];
        return out * TARGET_SCALE;
    }
};

}
