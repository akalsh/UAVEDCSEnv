// Offline diagnostics: node 0 is the shared depot. Every vector is a separate
// sortie.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <numeric>
#include <vector>
using namespace std;
struct Trip {
  int v;
  vector<int> x;
  double load = 0;
};
using Plan = vector<Trip>;
struct Edge {
  int a, b, v;
};
struct Audit {
  int n, m;
  const double *p, *speed, *cap, *q;
  vector<double> d;
  vector<vector<int>> near;
  double D(int i, int j) const { return d[i * (n + 1) + j]; }
  double side(int i, int j, int k) const {
    return (p[2 * j] - p[2 * i]) * (p[2 * k + 1] - p[2 * i + 1]) -
           (p[2 * k] - p[2 * i]) * (p[2 * j + 1] - p[2 * i + 1]);
  }
  double len(const Trip &t) const {
    double z = 0;
    for (int k = 1; k < (int)t.x.size(); k++)
      z += D(t.x[k - 1], t.x[k]);
    return z;
  }
  vector<double> sums(const Plan &plan) const {
    vector<double> a(m);
    vector<int> seen(n + 1);
    for (auto &t : plan) {
      double load = 0;
      for (int u : t.x)
        if (u) {
          seen[u]++;
          load += q[u];
        }
      assert(load <= cap[t.v] + 1e-6 && abs(t.load - load) < 1e-6);
      a[t.v] += len(t);
    }
    for (int i = 1; i <= n; i++)
      assert(seen[i] == 1);
    return a;
  }
  double ms(const vector<double> &a) const {
    double z = 0;
    for (int i = 0; i < m; i++)
      z = max(z, a[i] / speed[i]);
    return z;
  }
  void record(const Plan &plan, double *&out, bool geometry = false) {
    auto a = sums(plan);
    *out++ = accumulate(a.begin(), a.end(), 0.);
    *out++ = ms(a);
    int cnt = 0;
    double hub = 0;
    for (auto &t : plan)
      if (t.x.size() > 2) {
        cnt++;
        hub += D(0, t.x[1]) + D(0, t.x[t.x.size() - 2]);
      }
    *out++ = cnt;
    *out++ = hub;
    if (!geometry)
      return;
    vector<int> own(n + 1);
    vector<Edge> e;
    for (auto &t : plan)
      for (int j = 1; j < (int)t.x.size(); j++) {
        int u = t.x[j - 1], v = t.x[j];
        if (v)
          own[v] = t.v;
        if (u != v)
          e.push_back({u, v, t.v});
      }
    int inner = 0, outer = 0, local = 0;
    for (int i = 0; i < (int)e.size(); i++)
      for (int j = 0; j < i; j++) {
        auto [u, v, r] = e[i];
        auto [w, x, s] = e[j];
        if (r == s || u == w || u == x || v == w || v == x)
          continue;
        if (side(u, v, w) * side(u, v, x) < 0 &&
            side(w, x, u) * side(w, x, v) < 0) {
          if (u && v && w && x)
            inner++;
          else
            outer++;
        }
      }
    for (int i = 1; i <= n; i++)
      for (int j = 0; j < 5; j++)
        local += own[i] == own[near[i][j]];
    *out++ = 100. * inner / n;
    *out++ = 100. * outer / n;
    *out++ = 100. * local / (5 * n);
  }
  // Exact shortest depot tour for a fixed set of customers; long outliers use
  // 2-opt.
  bool order(Trip &t) {
    int k = int(t.x.size()) - 2;
    if (k < 3)
      return true;
    if (k > 14) {
      bool change = true;
      while (change) {
        change = false;
        for (int i = 1; i < k; i++)
          for (int j = i + 1; j <= k; j++) {
            auto &x = t.x;
            if (D(x[i - 1], x[i]) + D(x[j], x[j + 1]) >
                D(x[i - 1], x[j]) + D(x[i], x[j + 1]) + 1e-9) {
              reverse(x.begin() + i, x.begin() + j + 1);
              change = true;
            }
          }
      }
      return false;
    }
    auto x = t.x;
    int full = (1 << k) - 1;
    vector<double> dp((full + 1) * k, 1e20);
    vector<int> prev(dp.size(), -1);
    for (int i = 0; i < k; i++)
      dp[(1 << i) * k + i] = D(0, x[i + 1]);
    for (int mask = 1; mask <= full; mask++)
      for (int left = mask; left; left &= left - 1) {
        int i = __builtin_ctz(left);
        for (int next = full ^ mask; next; next &= next - 1) {
          int j = __builtin_ctz(next);
          int at = (mask | (1 << j)) * k + j;
          double z = dp[mask * k + i] + D(x[i + 1], x[j + 1]);
          if (z < dp[at]) {
            dp[at] = z;
            prev[at] = i;
          }
        }
      }
    int i = -1;
    double best = 1e30;
    for (int j = 0; j < k; j++)
      if (double z = dp[full * k + j] + D(x[j + 1], 0); z < best) {
        best = z;
        i = j;
      }
    if (best + 1e-8 < len(t))
      for (int pos = k; pos; pos--) {
        t.x[pos] = x[i + 1];
        int j = prev[full * k + i];
        full ^= 1 << i;
        i = j;
      }
    return true;
  }
  // Relocate one customer or exchange two, rejecting any move that increases
  // fleet makespan.
  void polish(Plan &plan, bool across, bool swap_only = false) {
    auto a = sums(plan);
    vector<int> which(n + 1), pos(n + 1), mark(plan.size(), 0);
    int tick = 0;
    auto refresh = [&](int i) {
      auto &x = plan[i].x;
      for (int j = 1; j + 1 < (int)x.size(); j++) {
        which[x[j]] = i;
        pos[x[j]] = j;
      }
    };
    for (int i = 0; i < (int)plan.size(); i++)
      refresh(i);
    for (int pass = 0; pass < 6; pass++) {
      int moves = 0;
      for (int u = 1; u <= n; u++) {
        int i = which[u], k = pos[u];
        auto &A = plan[i];
        int r = A.v;
        int l = A.x[k - 1], h = A.x[k + 1];
        double limit = ms(a);
        double best = -1e-8;
        int bi = -1, bk = 0, bv = 0;
        tick++;
        auto candidate = [&](int j) {
          if (i == j || mark[j] == tick)
            return;
          mark[j] = tick;
          auto &B = plan[j];
          int s = B.v;
          auto consider = [&](double da, double db, int z, int v) {
            if (da + db >= best)
              return;
            if (r != s && ((a[r] + da) / speed[r] > limit + 1e-9 ||
                           (a[s] + db) / speed[s] > limit + 1e-9))
              return;
            best = da + db;
            bi = j;
            bk = z;
            bv = v;
          };
          for (int z = 1; z < (int)B.x.size(); z++) {
            int w = B.x[z - 1], v = B.x[z];
            if (!swap_only && B.load + q[u] <= cap[s])
              consider(D(l, h) - D(l, u) - D(u, h), D(w, u) + D(u, v) - D(w, v),
                       z, 0);
            if (!v || A.load - q[u] + q[v] > cap[r] ||
                B.load - q[v] + q[u] > cap[s])
              continue;
            int y = B.x[z + 1];
            consider(D(l, v) + D(v, h) - D(l, u) - D(u, h),
                     D(w, u) + D(u, y) - D(w, v) - D(v, y), z, v);
          }
        };
        if (across) {
          for (int x : near[u])
            candidate(which[x]);
        } else
          for (int j = 0; j < (int)plan.size(); j++)
            if (plan[j].v == r)
              candidate(j);
        if (bi < 0)
          continue;
        auto &B = plan[bi];
        int s = B.v;
        double olda = len(A), oldb = len(B);
        A.load += q[bv] - q[u];
        B.load += q[u] - q[bv];
        if (bv)
          swap(A.x[k], B.x[bk]);
        else {
          A.x.erase(A.x.begin() + k);
          B.x.insert(B.x.begin() + bk, u);
        }
        a[r] += len(A) - olda;
        a[s] += len(B) - oldb;
        refresh(i);
        refresh(bi);
        moves++;
      }
      if (!moves)
        break;
      for (int i = 0; i < (int)plan.size(); i++) {
        auto &t = plan[i];
        double old = len(t);
        order(t);
        a[t.v] += len(t) - old;
        refresh(i);
      }
    }
  }
  void run(int steps, const short *act, double *out, bool full,
           int *routes = nullptr) {
    d.resize((n + 1) * (n + 1));
    near.resize(n + 1);
    for (int i = 0; i <= n; i++) {
      for (int j = 0; j <= n; j++)
        d[i * (n + 1) + j] =
            hypot(p[2 * i] - p[2 * j], p[2 * i + 1] - p[2 * j + 1]);
      if (!i)
        continue;
      vector<int> ids;
      for (int j = 1; j <= n; j++)
        if (j != i)
          ids.push_back(j);
      int K = min(20, n - 1);
      partial_sort(ids.begin(), ids.begin() + K, ids.end(),
                   [&](int u, int v) { return D(i, u) < D(i, v); });
      near[i].assign(ids.begin(), ids.begin() + K);
    }
    Plan plan;
    vector<int> current(m), tr(m), visited(n + 1);
    double util = 0;
    int returns = 0, can = 0, inner = 0, nn = 0, available = 0;
    double regret = 0, regret2 = 0;
    for (int t = 0; t < steps; t++) {
      vector<int> chosen(n + 1);
      for (int j = 0; j < m; j++) {
        int v = act[t * m + j];
        if (v >= m)
          chosen[v - m + 1] = 1;
      }
      for (int j = 0; j < m; j++) {
        int raw = act[t * m + j];
        assert(raw >= m || raw == j);
        int v = raw < m ? 0 : raw - m + 1, u = current[j];
        if (u == v)
          continue;
        if (!u) {
          tr[j] = plan.size();
          plan.push_back({j, {0}});
        }
        auto &T = plan[tr[j]];
        if (u) {
          double best = v ? D(u, v) : 1e20, free = best;
          for (int x = 1; x <= n; x++)
            if (!visited[x] && T.load + q[x] <= cap[j]) {
              best = min(best, D(u, x));
              if (!chosen[x])
                free = min(free, D(u, x));
            }
          if (v) {
            inner++;
            nn += D(u, v) <= best + 1e-9;
            regret += D(u, v) - best;
            regret2 += D(u, v) - free;
          } else if (free < 1e19) {
            available++;
          }
        }
        T.x.push_back(v);
        T.load += q[v];
        current[j] = v;
      }
      for (int x = 1; x <= n; x++)
        if (chosen[x])
          visited[x] = 1;
    }
    for (auto &t : plan) {
      if (t.x.back())
        t.x.push_back(0);
      util += t.load / cap[t.v];
    }
    if (routes) {
      // Emit vehicle, sortie and visit order indexed by customer 1..n. No
      // diagnostics in this path.
      for (auto &t : plan)
        order(t);
      polish(plan, false);
      polish(plan, true);
      auto loads = sums(plan);
      vector<int> num(m);
      for (auto &t : plan)
        if (t.x.size() > 2) {
          int trip = num[t.v]++;
          for (int j = 1; j + 1 < (int)t.x.size(); j++) {
            int *dest = routes + 3 * (t.x[j] - 1);
            dest[0] = t.v;
            dest[1] = trip;
            dest[2] = j - 1;
          }
        }
      return;
    }
    record(plan, out, true);
    *out++ = util / plan.size();
    *out++ = double(available) / plan.size();
    *out++ = double(nn) / inner;
    *out++ = regret / inner;
    *out++ = regret2 / inner;
    if (!full)
      return;
    int skipped = 0;
    for (auto &t : plan)
      skipped += !order(t);
    *out++ = skipped;
    record(plan, out);
    auto only_swap = plan;
    polish(only_swap, true, true);
    record(only_swap, out);
    polish(plan, false);
    record(plan, out);
    polish(plan, true);
    record(plan, out, true);
  }
};
extern "C" void audit(int n, int m, int steps, const double *p,
                      const double *speed, const double *cap, const double *q,
                      const short *act, double *out, int full) {
  Audit a{n, m, p, speed, cap, q};
  a.run(steps, act, out, full);
}

extern "C" void repair(int n, int m, int steps, const double *p,
                       const double *speed, const double *cap, const double *q,
                       const short *act, int *routes) {
  Audit a{n, m, p, speed, cap, q};
  a.run(steps, act, nullptr, true, routes);
}
