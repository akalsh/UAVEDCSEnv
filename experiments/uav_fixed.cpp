// Fixed-owner, immediate-dispatch, home-only routing for the 60/10 diagnostic.
// All sorties except the last on a UAV are followed by a full recharge. They
// commute: keep the one containing the smallest remaining index first.
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {
constexpr int M = 10, N = 64, HOME = 1, LIMIT = 11;
constexpr double W = 1200. / 650., INF = 1e30;
struct Drone { double speed, empty, capacity, battery, reserve; };
struct Problem {
    double d[N][N], demand[N], service[N], watts;
    Drone fleet[M];
    std::vector<int> tasks[M];
    void read() {
        for (auto &row : d) for (auto &x : row) std::cin >> x;
        for (int i = 4; i < N; ++i) std::cin >> demand[i] >> service[i];
        for (auto &u : fleet)
            std::cin >> u.speed >> u.empty >> u.capacity >> u.battery >> u.reserve;
        std::cin >> watts;
        for (auto &r : tasks) {
            int n;
            std::cin >> n;
            r.resize(n);
            for (auto &x : r) std::cin >> x;
        }
    }
};

struct Route {
    double unload = 0, charge = 0, claim = 0, wh = 0;
    int len = 0;
    std::array<unsigned char, 2 * LIMIT> seq{};
    double ready() const { return unload + charge; }
    double finish(double last) const { return unload <= last ? ready() : unload; }
};
Route append(Route a, const Route &b) {
    a.claim = a.ready() + b.claim;
    a.unload = a.ready() + b.unload;
    a.charge = b.charge;
    a.wh += b.wh;
    std::copy_n(b.seq.begin(), b.len, a.seq.begin() + a.len);
    a.len += b.len;
    return a;
}
using Plan = std::array<Route, M>;
struct Incumbent {
    Plan plan;
    double value = INF, seconds = INF, wh = INF;
    void consider(const Plan &p) {
        double last = 0, total = 0, t = 0;
        for (auto &r : p) last = std::max(last, r.claim), total += r.wh;
        for (auto &r : p) t = std::max(t, r.finish(last));
        if (t + W * total < value) {
            value = t + W * total;
            plan = p;
            seconds = t;
            wh = total;
        }
    }
};
struct Trip { int mask; Route r; };
struct Bounds {
    Route fast, cheap;
    double time = INF, wh = INF;
    void update(const Route &r, bool final) {
        double t = final ? r.unload : r.ready();
        if (t < time) time = t, fast = r;
        if (r.wh < wh) wh = r.wh, cheap = r;
    }
};
struct Single {
    int all;
    std::vector<Trip> first[LIMIT], final;
    std::vector<Bounds> dp;
    Bounds bounds;
    std::vector<Route> options;

    // Order mode visits consecutive indices. Free mode extends by any unused task.
    void trips(const Problem &p, int id, bool ordered, int mask, Route path, double load) {
        const auto &tasks = p.tasks[id];
        const Drone &u = p.fleet[id];
        int from = mask ? path.seq[path.len-1] : HOME;
        double hover = 80 + 28 * std::pow(u.empty + load, 1.5);
        double drag = .04 * u.speed * u.speed * u.speed;
        for (int i = 0; i < int(tasks.size()); ++i) {
            if (mask & (1 << i)) continue;
            if (ordered && mask && (!i || !(mask & (1 << (i-1))))) continue;
            int x = tasks[i];
            double next = load + p.demand[x];
            if (next > u.capacity - 1e-6) continue;
            double dt = p.d[from][x] / u.speed, home = p.d[x][HOME] / u.speed;
            double power = 80 + 28 * std::pow(u.empty + next, 1.5) + drag;
            Route r = path;
            r.seq[r.len++] = x;
            r.claim = path.unload;
            r.unload += dt + p.service[x];
            r.wh += ((hover + drag) * dt + hover * p.service[x]) / 3600;
            Route landed = r;
            landed.wh += power * home / 3600;
            // Direct escape is a lower bound on continuing with more payload.
            if (landed.wh > u.battery - u.reserve - 1e-4) continue;
            landed.unload += home + 15;
            landed.charge = landed.wh * 3600 / (.9 * p.watts);
            landed.seq[landed.len++] = HOME;
            int used = mask | (1 << i);
            first[__builtin_ctz(used)].push_back({used, landed});
            if (!ordered || i + 1 == int(tasks.size())) final.push_back({used, landed});
            trips(p, id, ordered, used, r, next);
        }
    }

    // Independent minima only bound enumeration: a faster prefix need not
    // dominate a slower one because it might trigger an extra terminal charge.
    const Bounds &prefix(int mask) {
        auto &b = dp[mask];
        if (b.time == INF) {
            for (const auto &trip : first[__builtin_ctz(mask)]) {
                if ((trip.mask & mask) != trip.mask) continue;
                const auto &rest = prefix(mask ^ trip.mask);
                b.update(append(trip.r, rest.fast), false);
                b.update(append(trip.r, rest.cheap), false);
            }
        }
        return b;
    }
    bool prepare(const Problem &p, int id, bool ordered) {
        int n = p.tasks[id].size();
        if (n > LIMIT) return false;
        all = (1 << n) - 1;
        if (!all) { bounds.update({}, true); return true; }
        trips(p, id, ordered, 0, {}, 0);
        for (int i = 0; i < n; ++i) if (first[i].empty()) return false;
        dp.resize(all + 1);
        dp[0].update({}, false);
        for (const auto &last : final) {
            const auto &b = prefix(all ^ last.mask);
            bounds.update(append(b.fast, last.r), true);
            bounds.update(append(b.cheap, last.r), true);
        }
        return true;
    }
    void enumerate(int mask, const Route &pre, const Route &last, double peak, double budget) {
        const auto &b = prefix(mask);
        double t = std::max(peak, pre.ready() + b.time + last.unload);
        double energy = pre.wh + b.wh + last.wh;
        if (t + W * energy > budget + 1e-8) return;
        if (!mask) { options.push_back(append(pre, last)); return; }
        for (const auto &trip : first[__builtin_ctz(mask)]) {
            if ((trip.mask & mask) == trip.mask)
                enumerate(mask ^ trip.mask, append(pre, trip.r), last, peak, budget);
        }
    }
};

struct Fleet {
    Single uav[M];
    Incumbent best;
    long nodes = 0, labels = 0;

    // Relax last dispatch C in [lo, hi): only force terminal charges already
    // implied by lo. Sweep makespan deadlines; at each deadline choose the
    // cheapest feasible route independently per UAV. If this lower bound is
    // not attained, split on a missed critical recharge and solve both halves.
    void branch(double lo, double hi) {
        ++nodes;
        struct Entry { double time; int id; const Route *r; };
        std::vector<Entry> events;
        for (int i = 0; i < M; ++i)
            for (const auto &r : uav[i].options)
                if (r.claim < hi) events.push_back({r.finish(lo), i, &r});
        std::sort(events.begin(), events.end(), [](auto a, auto b) { return a.time < b.time; });
        int active = 0;
        double wh = 0, bound = best.value, deadline = 0;
        const Route *selected[M]{};
        Plan relaxed;
        for (auto e : events) {
            auto &r = selected[e.id];
            if (r && r->wh <= e.r->wh) continue;
            if (r) wh -= r->wh;
            else ++active;
            r = e.r;
            wh += r->wh;
            if (active == M && e.time + W * wh < bound - 1e-9) {
                bound = e.time + W * wh;
                deadline = e.time;
                for (int i = 0; i < M; ++i) relaxed[i] = *selected[i];
            }
        }
        if (bound >= best.value - 1e-9) return;
        best.consider(relaxed);
        if (bound >= best.value - 1e-9) return;
        double last = 0;
        for (auto &r : relaxed) last = std::max(last, r.claim);
        for (auto &r : relaxed) {
            if (r.unload > lo && r.unload <= last && r.ready() > deadline) {
                double cut = (r.unload + last) / 2;
                branch(lo, cut);
                branch(cut, hi);
                return;
            }
        }
    }
    bool solve(const Problem &p, bool ordered) {
        Plan fast, cheap;
        double peak = 0, wh = 0;
        for (int i = 0; i < M; ++i) {
            if (!uav[i].prepare(p, i, ordered)) return false;
            auto &b = uav[i].bounds;
            fast[i] = b.fast;
            cheap[i] = b.cheap;
            peak = std::max(peak, b.time);
            wh += b.wh;
        }
        best.consider(fast);
        best.consider(cheap);
        for (auto &u : uav) {
            if (!u.all) u.options.push_back({});
            for (const auto &last : u.final)
                u.enumerate(u.all ^ last.mask, {}, last.r, peak, best.value - W * (wh - u.bounds.wh));
            labels += u.options.size();
        }
        branch(0, INF);
        return true;
    }
    void write() const {
        double peak = 0;
        for (const auto &r : best.plan) peak = std::max(peak, r.unload);
        std::cout << best.seconds << ' ' << best.wh << ' ' << labels << ' ' << nodes
                  << ' ' << best.seconds - peak << '\n';
        for (const auto &r : best.plan) {
            for (int j = 0; j < r.len; ++j) std::cout << int(r.seq[j]) << ' ';
            std::cout << '\n';
        }
    }
};
} // namespace

int main() {
    int batch, threads;
    if (!(std::cin >> batch >> threads) || threads < 1 || threads > 8) return 1;
    std::vector<Problem> inputs(batch);
    for (auto &p : inputs) p.read();
    if (!std::cin) return 1;
    std::cout << std::setprecision(16);
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int i = 0; i < batch * 2; ++i) {
        Fleet fleet;
        bool ok = fleet.solve(inputs[i/2], i%2 == 0);
        #pragma omp critical
        {
            std::cout << i/2 << ' ' << i%2 << ' ' << ok << '\n';
            if (ok) fleet.write();
        }
    }
}
