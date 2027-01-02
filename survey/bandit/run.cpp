#include "belief.hpp"
#include "policies.hpp"
#include <array>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace std;
constexpr int T = 20000;
struct World {
    int n, k;
    vector<int> starts;
    vector<vector<double>> means;
    void read() {
        cin >> n >> k;
        starts.resize(n);
        means.assign(n, vector<double>(k));
        for (int i = 0; i < n; i++) {
            cin >> starts[i];
            for (double &p : means[i])
                cin >> p;
        }
        if (!cin || n < 2 || k < 2 || starts.front())
            throw runtime_error("schedule");
    }
};
// Secondary robustness check, never observed by any policy.
World perturb(World d, int seed) {
    mt19937 rng(seed ^ 0xc19a45b7u);
    vector<int> order(d.k);
    iota(order.begin(), order.end(), 0);
    shuffle(order.begin(), order.end(), rng);
    auto noise = [&]() { return 2. * (rng() + .5) / 4294967296. - 1.; };
    int left = 0;
    for (int i = 0; i < d.n; i++) {
        auto row = d.means[i];
        for (int j = 0; j < d.k; j++) {
            double p = row[order[j]];
            d.means[i][j] = p + noise() * min({.03, .25 * p, .25 * (1. - p)});
        }
        if (i == 0)
            continue;
        int t = d.starts[i], right = i + 1 < d.n ? d.starts[i + 1] : T;
        d.starts[i] += int(noise() * .3 * min(t - left, right - t));
        left = t;
    }
    return d;
}

struct Score {
    double regret = 0;
    int rewards = 0, resets = 0;
};
template <class Agent> Score play(const World &d, int seed, Agent agent) {
    mt19937 rng(seed);
    Score out;
    int seg = 0;
    for (int t = 0; t < T; t++) {
        if (seg + 1 < d.n && t == d.starts[seg + 1])
            seg++;
        int a = agent.choose();
        if (a < 0 || a >= d.k)
            throw runtime_error("arm");
        auto &p = d.means[seg];
        int r = 0;
        for (int i = 0; i < d.k; i++) {
            const double u = (rng() + 0.5) / 4294967296.;
            if (i == a)
                r = int(u < p[i]);
        }
        out.regret += *max_element(p.begin(), p.end()) - p[a];
        out.rewards += r;
        agent.update(a, r);
    }
    out.resets = agent.resets;
    return out;
}
int main(int argc, char **argv) {
    if (argc != 4)
        throw runtime_error("expected first seed, seed count, perturb (0/1)");
    int start = stoi(argv[1]), count = stoi(argv[2]), changed = stoi(argv[3]);
    if (count < 1 || start < 0 || changed < 0 || changed > 1)
        throw runtime_error("arguments");
    array<World, 6> w;
    for (auto &d : w)
        d.read();
    const array<string, 7> names = {"W500",   "Global",   "S160",    "A2",
                                    "Belief", "NoChange", "NoRetest"};
    constexpr int total = 7;
    cout << "problem,seed,method,regret,reward,resets\n" << fixed << setprecision(8);
    vector<Score> scores(count * 6 * total);
#pragma omp parallel for schedule(dynamic) num_threads(4)
    for (int j = 0; j < count * 6; j++) {
        int seed = start + j % count;
        auto d = changed ? perturb(w[j / count], seed) : w[j / count];
        for (int m = 0; m < 4; m++)
            scores[j * total + m] = play(d, seed, Policy(seed + 31337, d.k, names[m]));
        for (int m = 4; m < total; m++)
            scores[j * total + m] = play(d, seed, Belief(d.k, static_cast<Mode>(m - 4)));
    }
    for (int j = 0; j < int(scores.size()); j++) {
        auto &v = scores[j];
        cout << j / total / count << "," << start + (j / total) % count << ","
             << names[j % total] << "," << v.regret << "," << v.rewards << "," << v.resets
             << "\n";
    }
}
