// Bounded exact-until-cap median string search on a layered word/epsilon WTN.
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace {
using Seq = std::vector<int>;
using Rows = std::vector<Seq>;
constexpr double tol = 1e-12;
struct State {
    Rows prefix_rows;
    std::vector<int> best_suffix_error;
    int token = 0;
    double bound = 0.;
};

struct Search {
    Rows options, refs;
    std::vector<double> weight;
    std::vector<Rows> suffix; // [reference][next column][reference suffix start]
    std::vector<Seq> pairdist;
    Seq best, prefix;
    double incumbent, frontier = std::numeric_limits<double>::infinity();
    int limit, visited = 0;
    int leaves = 0;

    Search(Rows choice, Rows evidence, std::vector<double> prob,
           Seq seed, double seed_risk, int cap)
        : options(std::move(choice)), refs(std::move(evidence)), weight(std::move(prob)),
          best(std::move(seed)), incumbent(seed_risk), limit(cap) {
        for (const auto &ref : refs) {
            int n = ref.size(), kmax = options.size();
            Rows d(kmax + 1, Seq(n + 1));
            for (int j = 0; j <= n; ++j) d[kmax][j] = n - j;
            for (int k = kmax - 1; k >= 0; --k) {
                for (int j = n; j >= 0; --j) {
                    int b = j == n ? kmax + n + 1 : 1 + d[k][j + 1];
                    for (int t : options[k]) {
                        if (!t) b = std::min(b, d[k+1][j]);
                        else {
                            b = std::min(b, 1 + d[k+1][j]);
                            if (j<n) b = std::min(b, (t != ref[j]) + d[k+1][j+1]);
                        }
                    }
                    d[k][j] = b;
                }
            }
            suffix.push_back(std::move(d));
        }
        for (const auto &a : refs) {
            Seq distances;
            for (const auto &b : refs) {
                Seq row(b.size()+1);
                std::iota(row.begin(),row.end(),0);
                for (int t : a) row = advance(row, b, t);
                distances.push_back(row.back());
            }
            pairdist.push_back(std::move(distances));
        }
    }

    static Seq advance(const Seq &r, const Seq &reference, int token) {
        if (!token) return r;
        Seq updated(r.size());
        updated[0] = r[0] + 1;
        for (std::size_t j = 1; j < r.size(); ++j)
            updated[j] = std::min({r[j] + 1, updated[j-1] + 1,
                                    r[j-1] + (reference[j-1] != token)});
        return updated;
    }

    State start() const {
        State s;
        for (const Seq &ref : refs) {
            Seq row(ref.size()+1);
            std::iota(row.begin(),row.end(),0);
            s.prefix_rows.push_back(std::move(row));
        }
        return s;
    }

    // For each evidence phrase allow its own optimal suffix through the remaining WTN.
    // This relaxes the single common path and is therefore a lower bound. Any common
    // resulting string must also satisfy d(x,r_i)+d(x,r_j)>=d(r_i,r_j). Allocate
    // disjoint posterior weights to these inequalities so the tightened bound is valid.
    double lower_bound(const Rows &rows, int k) const {
        struct Pair {int gain, i, j;};
        const int n = refs.size();
        Seq mins(n);
        double ans = 0.;
        for (int i=0; i<n; ++i) {
            int v = std::numeric_limits<int>::max();
            for (std::size_t j=0; j<rows[i].size(); ++j)
                v = std::min(v, rows[i][j] + suffix[i][k][j]);
            mins[i] = v; ans += v * weight[i];
        }
        std::vector<Pair> pairs;
        for (int i=0; i<n; ++i) for (int j=i+1; j<n; ++j) {
            int gain = pairdist[i][j]-mins[i]-mins[j];
            if (gain > 0) pairs.push_back({gain,i,j});
        }
        std::stable_sort(pairs.begin(),pairs.end(),[](auto a,auto b){return a.gain>b.gain;});
        auto free = weight;
        for (const auto &p : pairs) {
            double m = std::min(free[p.i],free[p.j]);
            ans += m * p.gain; free[p.i] -= m; free[p.j] -= m;
        }
        return ans;
    }

    void visit(State &s, int k) {
        if (s.bound >= incumbent - tol) return;
        if (visited >= limit) { frontier = std::min(frontier,s.bound); return; }
        ++visited;
        if (k == (int)options.size()) {
            ++leaves;
            double risk = 0.;
            for (std::size_t i=0; i<refs.size(); ++i) risk += weight[i]*s.prefix_rows[i].back();
            if (risk < incumbent - tol) {incumbent = risk; best = prefix;}
            return;
        }
        std::vector<State> children;
        for (int t : options[k]) {
            State c; c.token = t;
            for (std::size_t i=0; i<refs.size(); ++i) c.prefix_rows.push_back(advance(s.prefix_rows[i],refs[i],t));
            c.bound = lower_bound(c.prefix_rows,k+1);
            if (c.bound < incumbent - tol) children.push_back(std::move(c));
        }
        std::stable_sort(children.begin(),children.end(),[](const auto &a,const auto &b){return a.bound<b.bound;});
        for (auto &c : children) {
            if (c.token) prefix.push_back(c.token);
            visit(c,k+1);
            if (c.token) prefix.pop_back();
        }
    }
};

Rows unpack(int n, const int *offset, const int *values) {
    Rows data;
    for (int i=0; i<n; ++i) data.emplace_back(values+offset[i],values+offset[i+1]);
    return data;
}
}

extern "C" int solve_wtn(int slots, const int *slot_offsets, const int *slot_values,
                         int nrefs, const int *ref_offsets, const int *ref_values,
                         const double *prob, int seed_len, const int *seed, double seed_risk,
                         int budget, int *out, double *stats) {
    Search solver(unpack(slots,slot_offsets,slot_values),unpack(nrefs,ref_offsets,ref_values),
                  std::vector<double>(prob,prob+nrefs), Seq(seed,seed+seed_len), seed_risk,budget);
    State s = solver.start(); s.bound = solver.lower_bound(s.prefix_rows,0); solver.visit(s,0);
    std::copy(solver.best.begin(),solver.best.end(),out);
    stats[0]=solver.incumbent;
    stats[1]=std::min(solver.incumbent,solver.frontier);
    stats[2]=solver.visited; stats[3]=solver.leaves;
    return (int)solver.best.size();
}
