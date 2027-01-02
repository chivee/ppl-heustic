#pragma once
#include <algorithm>
#include <cmath>
#include <vector>

enum class Mode { Full, NoChange, NoRetest };

// Integral of a fixed binary sequence likelihood over a uniform Beta prior.
struct Marginal {
    double logfact[20002]{};
    Marginal() {
        for (int n = 1; n <= 20001; n++)
            logfact[n] = logfact[n - 1] + std::log(n);
    }
    double operator()(int s, int n) const {
        return logfact[s] + logfact[n - s] - logfact[n + 1];
    }
};
inline const Marginal marginal;

struct Belief {
    struct Arm {
        std::vector<int> sums{0};
        int last = 0;
    };
    std::vector<Arm> arms;
    int step = 0;
    Mode mode;
    int resets = 0;
    Belief(int size, Mode m) : arms(size), mode(m) {}
    int choose() const {
        double p = 0.0;
        for (const auto &a : arms)
            if (a.sums.size() >= 17)
                p = std::max(p, (a.sums.back() + .5) / a.sums.size());
        // A high incumbent has little upside. Sparse rewards need longer
        // observations. Probe neglected arms more often in between.
        double scale = std::max(.06, p);
        double high = scale / .45, low = .155 / scale;
        double limit = 180. * (1 + high * high * high * high * high + low * low * low * low);
        double best = -1;
        int choice = 0;
        for (int i = 0; i < int(arms.size()); ++i) {
            const auto &a = arms[i];
            int n = int(a.sums.size()) - 1;
            // Jeffreys Beta posterior for the retained observations.
            double mu = (a.sums.back() + 0.5) / (n + 1.);
            double variance = mu * (1 - mu) / (n + 2.);
            double age = step - a.last;
            double risk = mode == Mode::NoRetest ? 0. : 1.5 * std::max(0., age / limit - 0.6);
            double index = mu + 1.4 * std::sqrt(variance) + risk;
            if (!n)
                index = 2;
            if (index > best) {
                best = index;
                choice = i;
            }
        }
        return choice;
    }
    void trim(Arm &a, int count) {
        auto &s = a.sums;
        if (int(s.size()) <= count + 1)
            return;
        s.erase(s.begin(), s.end() - 1 - count);
        int start = s.front();
        for (auto &v : s)
            v -= start;
    }
    void update(int i, int reward) {
        auto &a = arms[i];
        if (mode != Mode::NoRetest && step - a.last > 180. * .6)
            trim(a, 5);
        a.last = ++step;
        auto &s = a.sums;
        s.push_back(s.back() + reward);
        int n = int(s.size()) - 1;
        if (mode == Mode::NoChange || n < 16 || n % 4)
            return;
        double base = marginal(s.back(), n);
        double strongest = 8.0;
        int keep = 0;
        // Scan dyadic suffixes for evidence of a rate change. This
        // threshold is a heuristic, not a posterior probability.
        for (int w = 8; w * 2 <= n; w *= 2) {
            double bf = marginal(s.back() - s[n - w], w) + marginal(s[n - w], n - w) - base;
            if (bf > strongest) {
                strongest = bf;
                keep = w;
            }
        }
        if (keep) {
            ++resets;
            trim(a, keep);
            for (auto &b : arms)
                if (&b != &a)
                    trim(b, 0);
        }
    }
};
