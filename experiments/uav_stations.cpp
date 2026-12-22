// U5 warm-start neighbourhood search with explicit charger stops and FIFO timing.
#define UAV_SEARCH_LIBRARY
#include "uav_search.cpp"

namespace {
using Stops = std::vector<int>;
using Tours = std::array<Stops, M>;
enum Mode { PAIRED, CONSTRUCT, STATIONS, FIXED, CROSS };
struct Instance : Problem {
    int plugs[FIRST];
    double watts[FIRST];
    Tours seeds[2];
    Mode mode;
    bool ban_outbound = false, direct = false, equal = false;
    bool repair() const { return mode >= STATIONS; }
    void read() {
        Problem::read();
        for (int i = HOME; i < FIRST; ++i) std::cin >> plugs[i] >> watts[i];
        int count = repair() ? 1 : mode == PAIRED ? 2 : 0;
        for (int j = 0; j < count; ++j) for (auto &stops : seeds[j]) {
            int n;
            if (!(std::cin >> n) || n < 0 || n > 4 * N) {
                std::cin.setstate(std::ios::failbit);
                return;
            }
            stops.resize(n);
            for (int &x : stops) std::cin >> x;
        }
    }
};

struct Leg {
    int station;
    double elapsed, charge, last_claim;
};
struct Timeline {
    std::vector<Leg> legs;
    double wh = 0;
};
using Fleet = std::array<Timeline, M>;

// A leg ends at a charge request (after unloading for home). With no voluntary
// waiting, all pickups up to that boundary can be collapsed into one interval.
bool build(const Instance &p, int id, const Stops &tour, Timeline &line) {
    line.legs.clear();
    line.wh = 0;
    const UAV &u = p.fleet[id];
    int prev = HOME;
    double load = 0, wh = 0, elapsed = 0, claim = -1;
    const double drag = .04 * u.speed * u.speed * u.speed;
    for (int x : tour) {
        if (x < HOME || x >= FIRST + N || x == prev ||
            (prev > HOME && prev < FIRST && x > HOME && x < FIRST)) return false;
        if (p.repair() && p.dist[prev][x] <= 0) return false;
        if (p.ban_outbound && prev == HOME && x > HOME && x < FIRST) return false;
        double mass = u.empty + load, power = 80 + 28 * mass * std::sqrt(mass);
        double flight = p.dist[prev][x] / u.speed;
        if (x >= FIRST) {
            claim = elapsed;
            load += p.demand[x];
            if (load > u.payload - 1e-6) return false;
            elapsed += p.service[x];
            wh += power * p.service[x] / 3600;
        }
        elapsed += flight;
        wh += (power + drag) * flight / 3600;
        if (wh > u.battery - u.reserve - 1e-4) return false;
        if (x < FIRST) {
            if (x == HOME) {
                if (load == 0) return false;
                elapsed += 15;
                load = 0;
            }
            line.legs.push_back({x, elapsed, wh * 3600 / (.9 * p.watts[x]), claim});
            line.wh += wh;
            elapsed = wh = 0;
            claim = -1;
        }
        prev = x;
    }
    return prev == HOME;
}

struct Result {
    double seconds = 0, wh = 0, mean = 0, queue = 0, public_queue = 0;
    int slow = 0, visits = 0;
    double delivery = 0, last_charge = 0;
    // ME scaled by 2400 for annealing; incumbents never include guide terms.
    double cost(bool equal) const {
        if (!PLANAR) return seconds;
        return delivery + (equal ? EQUAL * wh : 0.);
    }
    double guide(double progress, bool equal) const {
        return cost(equal) + (.28 - .24 * progress) * mean + (.12 - .10 * progress) * wh;
    }
    bool better(const Result &other, bool equal) const {
        return cost(equal) < other.cost(equal) || (cost(equal) == other.cost(equal) && wh < other.wh);
    }
};

Result evaluate(const Instance &p, const Fleet &fleet) {
    int next[M]{};
    double request[M], finish[M]{}, full[M]{}, final_wait[M]{}, free_at[FIRST][M]{};
    double last_claim = -1;
    Result s;
    for (int i = 0; i < M; ++i) {
        const auto &r = fleet[i];
        s.wh += r.wh;
        request[i] = r.legs.empty() ? INF : r.legs[0].elapsed;
    }
    while (true) {
        // Strict comparison retains the lower aircraft id for simultaneous requests.
        int i = std::min_element(request, request + M) - request;
        if (request[i] == INF) break;
        const auto &legs = fleet[i].legs;
        const auto &leg = legs[next[i]++];
        int k = leg.station;
        if (leg.last_claim >= 0)
            last_claim = std::max(last_claim, request[i] - leg.elapsed + leg.last_claim);
        double &available = *std::min_element(free_at[k], free_at[k] + p.plugs[k]);
        double wait = std::max(0., available - request[i]);
        s.queue += wait;
        if (k != HOME) ++s.visits, s.public_queue += wait;
        available = request[i] + wait + leg.charge;
        if (next[i] == int(legs.size())) {
            finish[i] = request[i];
            full[i] = available;
            final_wait[i] = wait;
            request[i] = INF;
        } else {
            if (PLANAR) s.last_charge = std::max(s.last_charge, available);
            request[i] = available + legs[next[i]].elapsed;
        }
    }
    // Remove speculative final recharges strictly after the last claim. They
    // cannot delay any earlier request or any subsequent nonterminal home visit:
    // every nonterminal unload has a later pickup, and home has a separate FIFO.
    for (int i = 0; i < M; ++i) {
        bool charge = finish[i] <= last_claim;
        if (!charge) s.queue -= final_wait[i];
        double done = charge ? full[i] : finish[i];
        if (PLANAR) {
            s.mean += finish[i] / M;
            if (finish[i] > s.delivery) s.delivery = finish[i], s.slow = i;
            if (charge) s.last_charge = std::max(s.last_charge, full[i]);
            s.seconds = std::max(s.seconds, done);
        } else {
            s.mean += done / M;
            if (done > s.seconds) s.seconds = done, s.slow = i;
        }
    }
    return s;
}

Fleet schedule(const Instance &p, const Tours &plan) {
    Fleet f;
    for (int i = 0; i < M; ++i)
        if (!build(p, i, plan[i], f[i])) throw std::runtime_error("invalid seed");
    return f;
}

// For maps without a home-only seed, insert farthest tasks first. Include
// outbound, inbound and two-sided recharge options around each new trip.
Tours construct(const Instance &p) {
    std::array<int, N> order;
    for (int i = 0; i < N; ++i) order[i] = i + FIRST;
    std::sort(order.begin(), order.end(), [&](int x, int y) {
        return p.dist[HOME][x] > p.dist[HOME][y];
    });
    Tours plan;
    Fleet f;
    for (int x : order) {
        double best = INF;
        Stops chosen;
        int owner = -1;
        for (int i = 0; i < M; ++i) {
            auto test = [&](const Stops &r) {
                if (!build(p, i, r, f[i])) return;
                auto s = evaluate(p, f);
                double value = s.cost(p.equal) + 3 * s.mean + .5 * s.wh;
                if (value < best) best = value, chosen = r, owner = i;
            };
            for (int j = 0; j < int(plan[i].size()); ++j) {
                Stops r = plan[i];
                r.insert(r.begin() + j, x);
                test(r);
            }
            auto append = [&](int out, int in) {
                Stops r = plan[i];
                if (out != HOME) r.push_back(out);
                r.push_back(x);
                if (in != HOME) r.push_back(in);
                r.push_back(HOME);
                test(r);
            };
            if (PLANAR) {
                // Common direct-only warm start wherever Base is feasible.
                // Otherwise enumerate independent optional out/back stops.
                int end = p.direct ? HOME + 1 : FIRST;
                for (int out = HOME; out < end; ++out)
                    for (int in = HOME; in < end; ++in) append(out, in);
            } else {
                int station = p.dist[x][2] < p.dist[x][3] ? 2 : 3;
                for (int flags = 0; flags < 4; ++flags)
                    append(flags & 1 ? station : HOME, flags & 2 ? station : HOME);
            }
            build(p, i, plan[i], f[i]);
        }
        if (owner < 0) throw std::runtime_error("no feasible insertion");
        plan[owner] = chosen;
        build(p, owner, chosen, f[owner]);
    }
    return plan;
}

// Shortest path over full-battery boundaries, ignoring queues only when
// proposing a move. Home labels need just the pickup prefix length; a public
// label also needs the last unload index, which determines the carried mass.
struct StationSplit {
    struct Label {
        double cost;
        const Label *parent;
        int end, site;
    };
    std::vector<std::array<Label, FIRST>> public_at;

    bool rebuild(const Instance &p, int id, Stops &r, bool fixed_homes) {
        int tasks[N], n = 0;
        bool boundary[N+1]{};
        for (int x : r) {
            if (x >= FIRST) tasks[n++] = x;
            if (x == HOME) boundary[n] = true;
        }
        if (!n) { r.clear(); return true; }
        const auto &u = p.fleet[id];
        const double usable = u.battery - u.reserve - 1e-4;
        const double drag = .04 * u.speed * u.speed * u.speed;
        double charge[FIRST];
        for (int h = HOME; h < FIRST; ++h) charge[h] = 3600 / (.9 * p.watts[h]);
        Label home[N+1];
        home[0] = {0, nullptr, 0, HOME};
        for (int i = 1; i <= n; ++i) home[i].cost = INF;
        // Grow once before storing parent links, not during the DP.
        if (int(public_at.size()) < n * (n+1)) public_at.resize(n * (n+1));
        for (int i = 0; i < n; ++i) {
            if (home[i].cost == INF) continue;
            auto *at = public_at.data() + i * (n+1);
            double hover[N+1], load = 0;
            int end = i;
            for (;; ++end) {
                double mass = u.empty + load;
                hover[end] = 80 + 28 * mass * std::sqrt(mass);
                for (int h = HOME+1; h < FIRST; ++h) at[end][h].cost = INF;
                if (end == n || (fixed_homes && end > i && boundary[end])) break;
                load += p.demand[tasks[end]];
                if (load > u.payload - 1e-6) break;
            }
            // From each reachable charge, extend through consecutive pickups
            // to the next charge. Also allow home -> public and public -> home
            // without a pickup in between, but never public -> public.
            for (int k = i; k <= end; ++k) {
                for (int site = k == i ? HOME : HOME+1; site < FIRST; ++site) {
                    const Label &from = site == HOME ? home[i] : at[k][site];
                    if (from.cost == INF) continue;
                    int prev = site;
                    double wh = 0, elapsed = 0;
                    for (int j = k; ; ++j) {
                        double power = hover[j] + drag;
                        auto land = [&](int h, Label &to) {
                            double flight = p.dist[prev][h] / u.speed;
                            double energy = wh + power * flight / 3600;
                            if (energy > usable || flight <= 0) return;
                            double cost = from.cost + elapsed + flight + EQUAL * energy;
                            if (h == HOME) cost += 15;
                            if (h != HOME || j != n) cost += charge[h] * energy;
                            if (cost < to.cost) to = {cost, &from, j, h};
                        };
                        if (j > i && (!fixed_homes || boundary[j])) land(HOME, home[j]);
                        if (prev == HOME || prev >= FIRST)
                            for (int h = HOME+1; h < FIRST; ++h) land(h, at[j][h]);
                        if (j == end) break;
                        int x = tasks[j];
                        double flight = p.dist[prev][x] / u.speed;
                        wh += (power * flight + hover[j] * p.service[x]) / 3600;
                        if (wh > usable || flight <= 0) break;
                        elapsed += flight + p.service[x];
                        prev = x;
                    }
                }
            }
        }
        if (home[n].cost == INF) return false;
        r.clear();
        for (const Label *a = &home[n]; a->parent; a = a->parent) {
            r.push_back(a->site);
            for (int j = a->end; j > a->parent->end; --j) r.push_back(tasks[j-1]);
        }
        std::reverse(r.begin(), r.end());
        return true;
    }
};

struct Optimizer {
    const Instance &p;
    Search search;
    Tours best{};
    StationSplit station_split{};
    uint64_t evaluated = 0;
    Result incumbent = [] { Result s; s.seconds = s.delivery = INF; return s; }();
    int pick(int n) { return search.pick(n); }

    // Direct edits can trade flight time for avoiding a queue; the compound
    // move can replace all public stops while keeping even the unloads fixed.
    bool station_move(Stops &r, int id, int i) {
        if (!pick(6)) return station_split.rebuild(p, id, r, true);
        int op = pick(4);
        if (op) {
            int start = i;
            while (r[i] == HOME || r[i] >= FIRST) {
                i = (i + 1) % r.size();
                if (i == start) { op = 0; break; }
            }
        }
        int station = HOME + 1 + pick(FIRST - HOME - 1);
        if (!op) r.insert(r.begin() + i, station);
        else if (op == 1) r.erase(r.begin() + i);
        else if (op == 2) r[i] = station;
        else {
            station = r[i];
            r.erase(r.begin() + i);
            r.insert(r.begin() + pick(r.size()), station);
        }
        return true;
    }

    // A pickup edit can require new outbound and return chargers together.
    // Keep the original home-only split for the non-repair modes.
    bool split(Stops &r, int id) {
        if (p.repair()) return station_split.rebuild(p, id, r, false);
        Route tasks;
        for (int x : r) if (x >= FIRST) tasks.task[tasks.n++] = x;
        if (!search.split(tasks, id, p.equal ? EQUAL : 0.)) return false;
        r.clear();
        for (int i = 0; i < tasks.n; ++i) {
            r.push_back(tasks.task[i]);
            if ((tasks.end >> i) & 1) r.push_back(HOME);
        }
        return true;
    }
    void keep(const Tours &plan, const Result &s) {
        if (s.better(incumbent, p.equal)) best = plan, incumbent = s;
    }
    void run(Tours plan, int steps, bool stations, double temp) {
        Fleet f = schedule(p, plan);
        Result s = evaluate(p, f);
        keep(plan, s);
        if (!steps) return;
        double cool = std::pow(.04 / temp, 1. / steps);
        Stops x, y;
        Timeline tx, ty;
        for (int step = 0; step < steps; ++step, temp *= cool) {
            int a = pick(4) ? pick(M) : s.slow, b = pick(M-1);
            if (b >= a) ++b;
            x = plan[a];
            if (x.empty()) continue;
            // S confines every edit to public sites. F stops before the
            // two-route operators; X has the entire neighbourhood.
            int i = pick(x.size()), op = pick(p.mode == FIXED ? 43 : 100);
            bool both = p.mode != STATIONS && op >= 43;
            if (p.mode == STATIONS || (p.repair() && op < 10)) {
                if (!station_move(x, a, i)) continue;
            } else if (op < 20) {
                // Matched number of attempts: Base can insert/remove home only.
                int station = stations && !p.repair() ? HOME + pick(FIRST - HOME) : HOME;
                if (x[i] >= FIRST || pick(4) == 0) x.insert(x.begin() + i, station);
                else if (x[i] == station || pick(2)) x.erase(x.begin() + i);
                else x[i] = station;
            } else if (op < 43) {
                int j = pick(x.size());
                if (i == j) continue;
                if (i > j) std::swap(i, j);
                if (op < 31) std::reverse(x.begin() + i, x.begin() + j + 1);
                else std::swap(x[i], x[j]);
                if (op >= (p.repair() ? 35 : 39) && !split(x, a)) continue;
            } else {
                y = plan[b];
                if (op >= 96) {
                    x.swap(y);
                    if (p.repair() && pick(2) && (!split(x, a) || !split(y, b))) continue;
                } else {
                    int j = pick(y.size() + 1);
                    int l = op < 80 ? 1 : 1 + pick(std::min(5, int(x.size()) - i));
                    int r = op < 62 || j == int(y.size()) ? 0 : op < 80 ? 1 :
                            pick(1 + std::min(5, int(y.size()) - j));
                    x.erase(x.begin() + i, x.begin() + i + l);
                    x.insert(x.begin() + i, y.begin() + j, y.begin() + j + r);
                    y.erase(y.begin() + j, y.begin() + j + r);
                    y.insert(y.begin() + j, plan[a].begin() + i, plan[a].begin() + i + l);
                    if (pick(3) == 0 && (!split(x, a) || !split(y, b))) continue;
                }
            }
            if (p.repair() && x == plan[a] && (!both || y == plan[b])) continue;
            if (!build(p, a, x, tx) || (both && !build(p, b, y, ty))) continue;
            std::swap(f[a], tx);
            if (both) std::swap(f[b], ty);
            Result trial = evaluate(p, f);
            ++evaluated;
            double progress = double(step) / steps;
            double delta = trial.guide(progress, p.equal) - s.guide(progress, p.equal);
            if (trial.better(incumbent, p.equal) || delta <= 0 || search.uniform() < std::exp(-delta / temp)) {
                plan[a].swap(x);
                if (both) plan[b].swap(y);
                keep(plan, trial);
                s = trial;
            } else {
                std::swap(f[a], tx);
                if (both) std::swap(f[b], ty);
            }
        }
    }
    void write() const {
        auto &s = incumbent;
        std::cout << s.seconds << ' ' << s.wh << ' ' << s.queue << ' ' << s.public_queue
                  << ' ' << s.visits;
        if (PLANAR) std::cout << ' ' << s.delivery << ' ' << s.last_charge;
        if (p.repair()) std::cout << ' ' << evaluated;
        std::cout << '\n';
        for (auto &r : best) {
            for (int x : r) std::cout << x << ' ';
            std::cout << '\n';
        }
    }
};
} // namespace

int main() {
    int n, starts, steps, threads, mode;
    unsigned seed;
    if (!(std::cin >> n >> starts >> steps >> threads >> mode >> seed) ||
        n < 0 || mode < PAIRED || mode > CROSS) return 1;
    bool equal = false, include_base = false;
    if (PLANAR) std::cin >> equal >> include_base;
    if (mode >= STATIONS && (!PLANAR || !equal || include_base)) return 1;
    std::vector<Instance> cases(n);
    for (int row = 0; row < n; ++row) {
        auto &p = cases[row];
        std::cin >> p.ban_outbound;
        if (PLANAR) std::cin >> p.direct;
        p.equal = equal;
        p.mode = Mode(mode);
        p.read();
        if (!std::cin) return 1;
        // Reject malformed/unsafe warm starts before entering OpenMP. A
        // throwing schedule inside a worker would instead abort the process.
        if (p.repair()) {
            Timeline line;
            std::array<int, N> counts{};
            for (int i = 0; i < M; ++i) {
                const Stops &r = p.seeds[0][i];
                if (!build(p, i, r, line)) {
                    std::cerr << "invalid seed for case " << row << ", UAV " << i << '\n';
                    return 2;
                }
                for (int x : r) if (x >= FIRST) ++counts[x - FIRST];
            }
            if (std::count(counts.begin(), counts.end(), 1) != N) {
                std::cerr << "invalid seed for case " << row << ": expected each pickup exactly once\n";
                return 2;
            }
        }
    }
    std::cout << std::setprecision(16);
    #pragma omp parallel for schedule(dynamic) num_threads(threads)
    for (int row = 0; row < n; ++row) {
        auto &p = cases[row];
        if (p.mode == CONSTRUCT) p.seeds[0] = p.seeds[1] = construct(p);
        int first_arm = p.mode == PAIRED || (include_base && p.direct) ? 0 : 1;
        for (int cs = first_arm; cs <= 1; ++cs) {
            Optimizer opt{p, Search{p, std::mt19937(2026 + row)}};
            for (int j = 0; j < starts; ++j) {
                opt.search.rng.seed(seed + 10000u * j + row);
                opt.run(j % 3 == 2 ? opt.best : p.seeds[p.repair() ? 0 : j % 2], steps, cs,
                        j % 3 == 2 ? 2. : (j < 2 ? 8. : 20.));
            }
            #pragma omp critical
            {
                std::cout << row << ' ' << cs << '\n';
                opt.write();
            }
        }
    }
}
