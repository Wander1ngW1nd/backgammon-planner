#pragma once
#include "benchmark.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

namespace backgammon::bench {
// Index 0 is the furthest point, as in mcts/backgammon_evaluation.py.
struct Side {
    int n[24]{}, bar, off, rear = 24, pips, home;
    unsigned closed = 0, occupied = 0, singles = 0;
    Side(const Position &p, int player)
        : bar(p.bar[player]), off(p.borne_off[player]), pips(25 * bar) {
        for (int i = 0; i < 24; ++i) {
            int k = n[i] = std::max(0, player ? -p.points[i] : p.points[23 - i]);
            if (!k)
                continue;
            pips += (24 - i) * k;
            rear = std::min(rear, i);
            occupied |= 1u << i;
            (k == 1 ? singles : closed) |= 1u << i;
        }
        home = std::popcount(closed >> 18);
    }

    double bonus(const Side &opp) const {
        unsigned blocks = closed;
        if (!opp.bar)
            blocks &= (1u << std::max(0, 23 - opp.rear)) - 1;
        unsigned adjacent = blocks & (blocks >> 1);
        double exposure = 0;
        for (unsigned bits = singles; bits; bits &= bits - 1) {
            int i = std::countr_zero(bits);
            int k = 0;
            double far = 0;
            for (int d = 1; d <= 12 && i + d < 24; ++d) {
                if (!opp.n[23 - i - d])
                    continue;
                if (d <= 6)
                    ++k;
                else
                    far = 0.08;
            }
            double q = (6 - k) / 6.0;
            double hit = 1 - q * q;
            if (opp.bar) {
                double entry = (6 - home) / 6.0;
                double e = i >= 18 ? 1.0 / 3 - 1.0 / 36 : 0;
                hit = e + (1 - e) * hit * entry * (opp.bar == 1 ? 0.5 : 0.12);
                far *= opp.bar == 1 ? entry * 0.30 : 0;
            }
            exposure += (i + 1) * (hit + far * (1 - hit));
        }
        return 5.0 * home + 1.5 * std::popcount((closed >> 18) & 7u) +
               2.2 * std::popcount(adjacent) + 1.6 * std::popcount(adjacent & (adjacent >> 1)) +
               2.5 * std::popcount(closed & 56u) + opp.bar * (3.0 + 0.22 * home * home) -
               0.44 * exposure - 0.60 * std::popcount(singles);
    }
};

// contact_weights.npz, row-major matrices, opponent first.
inline double contact(const Side &other, const Side &actor, const Weights &weights) {
    const auto &w = weights.layers;
    float x[202]{}, h[96], g[48];
    int i = 0;
    for (auto s : {&other, &actor}) {
        int offset = i / 96;
        for (int j = 23; j >= 0; --j) {
            int n = s->n[j];
            x[i++] = n >= 1;
            x[i++] = n >= 2;
            x[i++] = n >= 3;
            x[i++] = std::max(0, n - 3) / 3.f;
        }
        x[192 + offset] = s->pips / 167.f;
        x[194 + offset] = s->bar / 3.f;
        x[196 + offset] = s->off / 15.f;
        x[198 + offset] = s->home / 6.f;
        x[200 + offset] = (s->bar ? 25 : 24 - s->rear) / 25.f;
    }
    auto layer = [&](auto &in, auto &out, int k) {
#ifdef __APPLE__
        // Match NumPy's row-major vector @ matrix with a separate bias add.
        cblas_sgemv(CblasRowMajor, CblasTrans, std::size(in), std::size(out), 1, w[k].data(),
                    std::size(out), in, 1, 0, out, 1);
        for (size_t j = 0; j < std::size(out); ++j)
            out[j] += w[k + 1][j];
#else
        std::copy(w[k + 1].begin(), w[k + 1].end(), out);
        auto weights = w[k].data();
        for (auto v : in) {
            if (v != 0)
                for (unsigned j = 0; j < std::size(out); ++j)
                    out[j] += v * weights[j];
            weights += std::size(out);
        }
#endif
        for (auto &v : out)
            v = std::max(0.f, v);
    };
    layer(x, h, 0);
    layer(h, g, 2);
    float y = w[5][0];
#ifdef __APPLE__
    y += cblas_sdot(48, g, 1, w[4].data(), 1);
#else
    for (int j = 0; j < 48; ++j)
        y += g[j] * w[4][j];
#endif
    return weights.tanh32(y);
}

enum class Kind { Pip, Rich, Hybrid, Net };
inline double heuristic(const Position &p, Kind kind, const Weights &w) {
    Side a(p, 0), b(p, 1);
    bool white = p.side_to_move == Player::White;
    double lead = b.pips - a.pips;
    if (kind == Kind::Pip)
        return (white ? 1 : -1) *
               (lead + 5 * (std::popcount(b.singles) - std::popcount(a.singles))) / 450;
    bool interacting = a.bar || b.bar || a.rear + b.rear < 24;
    double score = interacting ? 0.85 * lead + a.bonus(b) - b.bonus(a)
                               : lead + 0.68 * (a.off - b.off) + 0.20 * (a.rear - b.rear);
    double base = (white ? 1 : -1) * std::tanh(score / 25);
    if (kind != Kind::Hybrid || !interacting)
        return base;
    return 0.6 * (white ? contact(b, a, w) : contact(a, b, w)) + 0.4 * base;
}
} // namespace backgammon::bench
