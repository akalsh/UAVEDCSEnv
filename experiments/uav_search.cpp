// Fixed 60/10 U5 proposal generator. The Python caller validates in UAVEDCSEnv.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
#ifdef UAV_PLANAR
constexpr bool PLANAR = true;
#else
constexpr bool PLANAR = false;
#endif
constexpr int N = 60, M = 10, FIRST = PLANAR ? 6 : 4, HOME = 1;
constexpr double INF = 1e30, EQUAL = 1200. / 650.;

struct UAV {
    double speed, empty, payload, battery, reserve;
};
struct Problem {
    double dist[N + FIRST][N + FIRST], demand[N + FIRST], service[N + FIRST], home_watts;
    UAV fleet[M];

    void read() {
        for (auto &row : dist) for (double &d : row) std::cin >> d;
        for (int i = FIRST; i < FIRST + N; ++i) std::cin >> demand[i] >> service[i];
        for (auto &u : fleet)
            std::cin >> u.speed >> u.empty >> u.payload >> u.battery >> u.reserve;
        std::cin >> home_watts;
    }
};

// `end` marks the last pickup of each home-to-home sortie.
struct Route {
    int n = 0;
    int task[N]{};
    uint64_t end = 0;
    double finish = 0, wh = 0, claim = 0, recharge = 0;
};
using Plan = std::array<Route, M>;
struct Score {
    double peak = 0, seconds = 0, mean = 0, wh = 0;
    int slow = 0;

    // Smooth the bottleneck and final-charge discontinuity while exploring.
    // Incumbents are always ranked using the unsmoothed objective.
    double guide(double progress, bool equal) const {
        double w = 0.15 + 0.85 * progress * progress;
        double energy = equal ? EQUAL : 0.04 + 0.2 * (1 - progress);
        return peak + w * (seconds - peak) + (0.6 - 0.5 * progress) * mean + energy * wh;
    }
};

Score score(const Plan &plan) {
    Score s;
    double last_claim = -1;
    for (const auto &r : plan) {
        last_claim = std::max(last_claim, r.claim);
        s.peak = std::max(s.peak, r.finish);
        s.mean += r.finish / M;
        s.wh += r.wh;
    }
    for (int i = 0; i < M; ++i) {
        const Route &r = plan[i];
        // Home has a dedicated plug per UAV. Unloading at or before the
        // last dispatch event starts another (mandatory) full recharge.
        double t = r.finish + (r.finish <= last_claim ? r.recharge : 0);
        if (t > s.seconds) s.seconds = t, s.slow = i;
    }
    return s;
}

struct Best {
    double coefficient, value = INF, seconds = INF, wh = INF;
    Plan plan{};

    void consider(const Plan &p, const Score &s) {
        double v = s.seconds + coefficient * s.wh;
        if (v < value || (v == value && s.wh < wh)) {
            value = v;
            seconds = s.seconds;
            wh = s.wh;
            plan = p;
        }
    }
    void write() const {
        std::cout << seconds << ' ' << wh << '\n';
        for (const auto &r : plan) {
            for (int i = 0; i < r.n; ++i) {
                std::cout << r.task[i] << ' ';
                if ((r.end >> i) & 1) std::cout << HOME << ' ';
            }
            std::cout << '\n';
        }
    }
};

struct Search {
    const Problem &p;
    std::mt19937 rng;
    Best time{0}, equal{EQUAL};
    double initial = INF;
    int accepted = 0;

    unsigned pick(unsigned n) { return rng() % n; }
    double uniform() { return (rng() + 0.5) / 4294967296.; }

    // Shortest-path split DP. Each arc i -> j+1 is one uninterrupted sortie.
    // A feasible direct return from j implies a feasible escape after each
    // earlier pickup by triangle inequality and nondecreasing carried mass.
    // Intermediate home visits always recharge: this UAV still has work.
    bool split(Route &r, int id, double wh_weight) const {
        if (!r.n) { r = {}; return true; }
        const auto &u = p.fleet[id];
        const double drag = 0.04 * u.speed * u.speed * u.speed;
        struct Label { double cost, t, wh; uint64_t end; } dp[N+1];
        dp[0] = {};
        for (int i = 1; i <= r.n; ++i) dp[i].cost = INF;
        for (int i = 0; i < r.n; ++i) {
            if (dp[i].cost == INF) continue;
            double load = 0, wh = 0, elapsed = 0;
            int prev = HOME;
            double power = 80 + 28 * u.empty * std::sqrt(u.empty);
            for (int j = i; j < r.n; ++j) {
                int node = r.task[j];
                load += p.demand[node];
                if (load > u.payload - 1e-6) break;
                double claim = dp[i].t + elapsed;
                double flight = p.dist[prev][node] / u.speed;
                elapsed += flight + p.service[node];
                wh += ((power + drag) * flight + power * p.service[node]) / 3600;
                double mass = u.empty + load;
                power = 80 + 28 * mass * std::sqrt(mass);
                double home = p.dist[node][HOME] / u.speed;
                double trip = wh + (power + drag) * home / 3600;
                if (trip > u.battery - u.reserve - 1e-4) break;
                double charge = trip * 3600 / (0.9 * p.home_watts);
                double t = dp[i].t + elapsed + home + 15 + (j + 1 == r.n ? 0 : charge);
                double energy = dp[i].wh + trip;
                double cost = t + wh_weight * energy;
                if (cost < dp[j+1].cost) {
                    dp[j+1] = {cost, t, energy, dp[i].end | (uint64_t(1) << j)};
                    if (j + 1 == r.n) r.claim = claim, r.recharge = charge;
                }
                prev = node;
            }
        }
        if (dp[r.n].cost == INF) return false;
        r.finish = dp[r.n].t;
        r.wh = dp[r.n].wh;
        r.end = dp[r.n].end;
        return true;
    }

    // Farthest-first cheapest insertion, varying both radial priority and
    // load-balancing pressure across starts. Each insertion re-splits the UAV.
    Plan construct(double jitter, double weight) {
        std::array<std::pair<double,int>, N> order;
        for (int i = 0; i < N; ++i) {
            int x = i + FIRST;
            order[i] = {p.dist[HOME][x] + jitter * uniform(), x};
        }
        std::sort(order.rbegin(), order.rend());
        Plan plan{};
        double balance = 0.25 + uniform();
        for (auto [_, x] : order) {
            double best = INF;
            Route chosen;
            int id = -1;
            for (int k = 0; k < M; ++k) {
                const Route &old = plan[k];
                for (int at = 0; at <= old.n; ++at) {
                    Route r = old;
                    std::copy_backward(r.task + at, r.task + r.n, r.task + r.n + 1);
                    r.task[at] = x;
                    ++r.n;
                    if (!split(r, k, weight)) continue;
                    double cost = r.finish - old.finish + balance * r.finish +
                                  2.0 * (r.wh - old.wh);
                    if (cost < best) best = cost, chosen = r, id = k;
                }
            }
            if (id < 0) throw std::runtime_error("failed insertion");
            plan[id] = chosen;
        }
        return plan;
    }

    // Replace an interval with a (possibly reversed) interval of another UAV.
    static void replace(Route &a, int pos, int len, const Route &b, int j, int n, bool flip) {
        if (n > len) std::copy_backward(a.task + pos + len, a.task + a.n, a.task + a.n + n - len);
        if (n < len) std::copy(a.task + pos + len, a.task + a.n, a.task + pos + n);
        for (int i = 0; i < n; ++i) a.task[pos+i] = b.task[j + (flip ? n-1-i : i)];
        a.n += n - len;
    }

    void anneal(Plan &plan, int steps, bool weighted, double weight) {
        Score s = score(plan);
        initial = std::min(initial, s.seconds);
        time.consider(plan, s);
        equal.consider(plan, s);
        double temp = weighted ? 25 : 15;
        double cooling = std::pow(0.12 / temp, 1. / steps);
        for (int step = 0; step < steps; ++step, temp *= cooling) {
            double progress = double(step) / steps;
            int a = pick(4) ? pick(M) : s.slow;
            if (!plan[a].n) continue;
            int b = pick(M-1);
            if (b >= a) ++b;
            Route &x = plan[a], &y = plan[b];
            const Route oldx = x, oldy = y;
            int op = pick(100);
            bool both = op >= 20;
            if (!both) {
                int i = pick(x.n), j = pick(x.n);
                if (i == j) continue;
                if (i > j) std::swap(i,j);
                if (op < 10) std::reverse(x.task+i, x.task+j+1);
                else if (op < 15) std::swap(x.task[i], x.task[j]);
                else std::rotate(x.task+i, x.task+i+1+pick(j-i), x.task+j+1);
            } else {
                // Relocate, swap, block exchange, and whole-route reassignment.
                int l = op < 65 ? 1 : 1 + pick(std::min(4,x.n));
                int r = op < 42 || !y.n ? 0 : op < 65 ? 1 : pick(std::min(4,y.n)+1);
                if (op >= 96) l = x.n, r = y.n;
                int i = pick(x.n-l+1), j = pick(y.n-r+1);
                replace(x, i, l, oldy, j, r, pick(2));
                replace(y, j, r, oldx, i, l, pick(2));
            }
            if (split(x,a,weight) && (!both || split(y,b,weight))) {
                Score candidate = score(plan);
                time.consider(plan, candidate);
                equal.consider(plan, candidate);
                double delta = candidate.guide(progress, weighted) - s.guide(progress, weighted);
                if (delta <= 0 || uniform() < std::exp(-delta / temp)) {
                    s = candidate;
                    ++accepted;
                    continue;
                }
            }
            x = oldx;
            y = oldy;
        }
    }

    void run(int starts, int steps) {
        for (int i = 0; i < starts; ++i) {
            bool weighted = i % 3 == 2;
            double weight = weighted ? 5 : 0;
            Plan plan = construct(i ? uniform() * 2000 : 0, weight);
            anneal(plan, steps, weighted, weight);
        }
    }
};
} // namespace

#ifndef UAV_SEARCH_LIBRARY
int main() {
    int batch, starts, steps, threads;
    if (!(std::cin >> batch >> starts >> steps >> threads)) return 1;
    std::vector<Problem> problems(batch);
    for (auto &p : problems) p.read();
    if (!std::cin) return 1;
    std::cout << std::setprecision(16);
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int row = 0; row < batch; ++row) {
        Search search{problems[row], std::mt19937(2026 + row)};
        search.run(starts, steps);
        #pragma omp critical
        {
            std::cout << row << ' ' << search.initial << ' ' << search.accepted << '\n';
            search.time.write();
            search.equal.write();
            std::cout.flush();
        }
    }
}
#endif
