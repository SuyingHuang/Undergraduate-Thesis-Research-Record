#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#endif
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#endif

namespace lda {

struct NodeConfig {
    double capacity, kappa, phi, tau, w;
    double queue_weight, paoi_weight, energy_weight;
    double energy_limit, future_frequency, old_left;
    int enum_limit, neighbor_budget;
};

template <typename T, std::size_t Inline = 64>
class SmallBuffer {
public:
    explicit SmallBuffer(int n) : size_(n) {
        if (n < 0) throw std::invalid_argument("negative workspace size");
        if (static_cast<std::size_t>(n) > Inline) storage_.resize(n);
    }

    T* data() { return storage_.empty() ? inline_.data() : storage_.data(); }
    const T* data() const { return storage_.empty() ? inline_.data() : storage_.data(); }
    T& operator[](int i) { return data()[i]; }
    const T& operator[](int i) const { return data()[i]; }
    T* begin() { return data(); }
    T* end() { return data() + size_; }
    const T* begin() const { return data(); }
    const T* end() const { return data() + size_; }
    int size() const { return size_; }

private:
    int size_;
    std::array<T, Inline> inline_;
    std::vector<T> storage_;
};

// NumPy's contiguous double reduction uses eight lanes and merges pairs.
inline double numpy_sum(const double* x, int n) {
    if (n < 8) {
        double sum = -0.0;
        for (int i = 0; i < n; ++i) sum += x[i];
        return sum + 0.0;
    }
    if (n <= 128) {
        double s[8];
        std::copy_n(x, 8, s);
        int i = 8;
        for (; i < n - n % 8; i += 8) {
            for (int j = 0; j < 8; ++j) s[j] += x[i + j];
        }
        double sum = ((s[0] + s[1]) + (s[2] + s[3])) +
                     ((s[4] + s[5]) + (s[6] + s[7]));
        for (; i < n; ++i) sum += x[i];
        return sum;
    }
    int midpoint = n / 2;
    midpoint -= midpoint % 8;
    return numpy_sum(x, midpoint) + numpy_sum(x + midpoint, n - midpoint);
}

inline double numpy_sum(const SmallBuffer<double>& a) {
    return numpy_sum(a.data(), a.size());
}

inline void node_metrics(int n, const double* L, const double* f, const double* available,
                         const NodeConfig& cfg, double* leftover, double* paoi, double* energy) {
    for (int i = 0; i < n; ++i) {
        const double t = std::max(0.0, available[i]);
        const double served = std::min(L[i], f[i] * t / cfg.phi);
        const double raw_left = std::max(0.0, L[i] - served);
        leftover[i] = raw_left <= 1e-6 ? 0.0 : raw_left;
        energy[i] = cfg.kappa * cfg.phi * (f[i] * f[i]) * (L[i] - leftover[i]);
    }
    const double future = cfg.tau + cfg.w * cfg.phi *
                                      (cfg.old_left + numpy_sum(leftover, n)) /
                                      cfg.future_frequency;
    for (int i = 0; i < n; ++i) {
        const double complete = (cfg.tau - std::max(0.0, available[i])) +
            (f[i] > 0 ? cfg.phi * (L[i] - leftover[i]) / f[i] : 0.0);
        paoi[i] = L[i] > 0.0 ? (leftover[i] > 0.0 ? future : complete) : 0.0;
    }
}

namespace numerics {

using Dot64 = double (*)(std::int64_t, const double*, std::int64_t, const double*, std::int64_t);
using Dot32 = double (*)(int, const double*, int, const double*, int);
inline Dot64 dot64 = nullptr;
inline Dot32 dot32 = nullptr;

#if defined(__x86_64__) && defined(__GNUC__)
using VectorUnary = __m512d (*)(__m512d);
using VectorBinary = __m512d (*)(__m512d, __m512d);
inline VectorUnary vector_cbrt = nullptr;
inline VectorBinary vector_pow = nullptr;

__attribute__((target("avx512f"))) inline double svml_cbrt(double x) {
    return _mm512_cvtsd_f64(vector_cbrt(_mm512_set1_pd(x)));
}

__attribute__((target("avx512f"))) inline double svml_pow(double x, double exponent) {
    return _mm512_cvtsd_f64(vector_pow(_mm512_set1_pd(x), _mm512_set1_pd(exponent)));
}
#endif

// Use the NumPy wheel's already mapped kernels when they are exported.
// This preserves the reference's SIMD and BLAS rounding without a Python
// callback. Platforms without these exports use scalar IEEE arithmetic.
inline void load_numpy_arithmetic(const char* module_path, bool avx512) {
#if defined(__linux__)
    void* module = dlopen(module_path, RTLD_NOW | RTLD_NOLOAD);
    if (!module) return;
    dot64 = reinterpret_cast<Dot64>(dlsym(module, "scipy_cblas_ddot64_"));
    dot32 = reinterpret_cast<Dot32>(dlsym(module, "cblas_ddot"));
#if defined(__x86_64__) && defined(__GNUC__)
    if (avx512 && __builtin_cpu_supports("avx512f")) {
        vector_cbrt = reinterpret_cast<VectorUnary>(dlsym(module, "__svml_cbrt8_ha"));
        vector_pow = reinterpret_cast<VectorBinary>(dlsym(module, "__svml_pow8_ha"));
    }
#endif
    dlclose(module);
#else
    (void)module_path;
    (void)avx512;
#endif
}

inline double cbrt(double x) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (vector_cbrt) return svml_cbrt(x);
#endif
    return std::cbrt(x);
}

inline double pow(double x, double exponent) {
#if defined(__x86_64__) && defined(__GNUC__)
    if (vector_pow) return svml_pow(x, exponent);
#endif
    return std::pow(x, exponent);
}

inline double cube(double x) { return pow(x, 3.0); }

}  // namespace numerics

namespace kkt {

template <typename T, std::size_t Inline = 64>
using Buffer = SmallBuffer<T, Inline>;

using Doubles = Buffer<double>;
using Mask = Buffer<unsigned char>;

inline double sq(double x) { return x * x; }
inline double cube(double x) { return numerics::cube(x); }

inline double spacing(double x) {
    return std::nextafter(x, std::numeric_limits<double>::infinity()) - x;
}

inline bool mandatory_partial(double l, double t, const NodeConfig& cfg) {
    if (l <= 1e-6) return false;
    if (t <= 0.0) return true;
    const double minimum = cfg.phi * std::max(0.0, l - 1e-6) / t;
    return minimum > cfg.capacity * (1 + 1e-12) ||
           (cfg.energy_limit >= 0.0 &&
            cfg.kappa * cfg.phi * l * sq(minimum) > cfg.energy_limit * (1 + 1e-10));
}

// Sort by the comparator, retaining input order on ties without allocating.
template <typename Less>
inline void stable_order(int* order, int n, Less less) {
    for (int i = 1; i < n; ++i) {
        const int next = order[i];
        int j = i;
        while (j > 0 && less(next, order[j - 1])) {
            order[j] = order[j - 1];
            --j;
        }
        order[j] = next;
    }
}

inline void trim_capacity(Doubles& x, const Doubles& lo) {
    double used = numpy_sum(x);
    if (used <= 1.0) return;
    int largest = 0;
    for (int i = 1; i < x.size(); ++i) {
        if (x[i] - lo[i] > x[largest] - lo[largest]) largest = i;
    }
    x[largest] = std::max(lo[largest], std::nextafter(x[largest] - (used - 1.0), lo[largest]));
    if (numpy_sum(x) <= 1.0) return;

    Buffer<int> order(x.size());
    for (int i = 0; i < x.size(); ++i) order[i] = i;
    stable_order(order.data(), x.size(),
                 [&](int i, int j) { return x[i] - lo[i] > x[j] - lo[j]; });
    for (int i : order) {
        used = numpy_sum(x);
        if (used <= 1.0) break;
        x[i] = std::max(lo[i], std::nextafter(x[i] - (used - 1.0), lo[i]));
    }
}

inline void fill_linear_ties(Doubles& x, const Doubles& lo, const Doubles& hi, const Mask& ties) {
    double left = 1.0 - numpy_sum(x);
    for (int i = 0; i < x.size(); ++i) {
        if (ties[i]) {
            const double add = std::min(std::max(left, 0.0), hi[i] - x[i]);
            x[i] += add;
            left -= add;
        }
    }
    trim_capacity(x, lo);
}

inline bool capacity_without_energy(const Doubles& lo, const Doubles& hi, const Mask& complete,
                                    const Doubles& delay, const Doubles& benefit, Doubles& x) {
    const int n = x.size();
    for (int i = 0; i < n; ++i) {
        x[i] = ((complete[i] && delay[i] > 0) || (!complete[i] && benefit[i] > 0)) ? hi[i] : lo[i];
    }
    if (numpy_sum(x) <= 1.0) return true;

    Buffer<int> reciprocal(n), linear(n);
    Doubles roots(n), leaves(n), reaches(n), rest(n);
    Buffer<double, 192> edges(3 * n);
    int nr = 0, nl = 0, no = 0, ne = 0;
    for (int i = 0; i < n; ++i) {
        if (complete[i] && delay[i] > 0.0 && hi[i] > lo[i]) {
            reciprocal[nr] = i;
            const double root = std::sqrt(delay[i]);
            roots[nr] = root;
            const double leave = sq(root / lo[i]);
            const double reach = sq(root / hi[i]);
            leaves[nr] = leave;
            reaches[nr++] = reach;
            if (std::isfinite(leave) && leave > 0.0) edges[ne++] = leave;
            if (std::isfinite(reach) && reach > 0.0) edges[ne++] = reach;
        } else if (!complete[i] && benefit[i] > 0.0 && hi[i] > lo[i]) {
            linear[nl++] = i;
            if (std::isfinite(benefit[i])) edges[ne++] = benefit[i];
        } else {
            rest[no++] = lo[i];
        }
    }
    std::sort(edges.begin(), edges.begin() + ne);
    double edge = std::numeric_limits<double>::infinity();
    Doubles curved(n), steps(n);
    const double rest_sum = numpy_sum(rest.data(), no);
    for (int j = 0; j < ne; ++j) {
        if (j && edges[j] == edges[j - 1]) continue;
        const double price = edges[j];
        const double root_price = std::sqrt(price);
        for (int k = 0; k < nr; ++k) {
            const int i = reciprocal[k];
            curved[k] = std::clamp(roots[k] / root_price, lo[i], hi[i]);
        }
        for (int k = 0; k < nl; ++k) {
            const int i = linear[k];
            steps[k] = benefit[i] > price ? hi[i] : lo[i];
        }
        const double demand = rest_sum + numpy_sum(curved.data(), nr) + numpy_sum(steps.data(), nl);
        if (demand <= 1.0) {
            edge = price;
            std::copy(lo.begin(), lo.end(), x.begin());
            for (int k = 0; k < nr; ++k) x[reciprocal[k]] = curved[k];
            Mask ties(n);
            std::fill(ties.begin(), ties.end(), 0);
            int count_ties = 0;
            for (int k = 0; k < nl; ++k) {
                const int i = linear[k];
                x[i] = steps[k];
                if (benefit[i] == edge) {
                    ties[i] = 1;
                    rest[count_ties++] = hi[i] - lo[i];
                }
            }
            if (numpy_sum(x) + numpy_sum(rest.data(), count_ties) >= 1.0) {
                fill_linear_ties(x, lo, hi, ties);
                return true;
            }
            break;
        }
    }
    std::copy(lo.begin(), lo.end(), x.begin());
    for (int k = 0; k < nl; ++k) {
        const int i = linear[k];
        if (benefit[i] >= edge) x[i] = hi[i];
    }
    int nf = 0;
    Buffer<int> free(n);
    for (int k = 0; k < nr; ++k) {
        const int i = reciprocal[k];
        if (edge <= leaves[k] && edge > reaches[k]) {
            x[i] = 0.0;
            free[nf] = k;
            rest[nf++] = roots[k];
        } else {
            x[i] = edge <= reaches[k] ? hi[i] : lo[i];
        }
    }
    if (nf) {
        const double weight = (1.0 - numpy_sum(x)) / numpy_sum(rest.data(), nf);
        for (int j = 0; j < nf; ++j) {
            const int k = free[j];
            const int i = reciprocal[k];
            x[i] = std::clamp(roots[k] * weight, lo[i], hi[i]);
        }
    }
    trim_capacity(x, lo);
    return true;
}

// Match scipy.optimize.brentq's interpolation, step selection, and stopping rule.
template <typename Residual>
inline bool brentq(Residual residual, double low, double high, double& dual) {
    double x_pre = low, x_cur = high, x_b = 0.0;
    double f_pre = residual(x_pre), f_cur = residual(x_cur), f_b = 0.0;
    double s_pre = 0.0, s_cur = 0.0;
    if (f_pre == 0.0) { dual = x_pre; return true; }
    if (f_cur == 0.0) { dual = x_cur; return true; }
    if (std::signbit(f_pre) == std::signbit(f_cur)) return false;
    for (int i = 0; i < 100; ++i) {
        if (f_pre != 0 && f_cur != 0 && std::signbit(f_pre) != std::signbit(f_cur)) {
            x_b = x_pre;
            f_b = f_pre;
            s_pre = s_cur = x_cur - x_pre;
        }
        if (std::abs(f_b) < std::abs(f_cur)) {
            x_pre = x_cur;
            x_cur = x_b;
            x_b = x_pre;
            f_pre = f_cur;
            f_cur = f_b;
            f_b = f_pre;
        }
        const double delta = (std::numeric_limits<double>::min() +
            4.0 * std::numeric_limits<double>::epsilon() * std::abs(x_cur)) / 2.0;
        const double bisect = (x_b - x_cur) / 2.0;
        if (f_cur == 0.0 || std::abs(bisect) < delta) {
            dual = x_cur;
            return true;
        }
        if (std::abs(s_pre) > delta && std::abs(f_cur) < std::abs(f_pre)) {
            double trial;
            if (x_pre == x_b) {
                trial = -f_cur * (x_cur - x_pre) / (f_cur - f_pre);
            } else {
                const double d_pre = (f_pre - f_cur) / (x_pre - x_cur);
                const double d_b = (f_b - f_cur) / (x_b - x_cur);
                trial = -f_cur * (f_b * d_b - f_pre * d_pre) / (d_b * d_pre * (f_b - f_pre));
            }
            if (2.0 * std::abs(trial) < std::min(std::abs(s_pre), 3.0 * std::abs(bisect) - delta)) {
                s_pre = s_cur;
                s_cur = trial;
            } else {
                s_pre = s_cur = bisect;
            }
        } else {
            s_pre = s_cur = bisect;
        }
        x_pre = x_cur;
        f_pre = f_cur;
        x_cur += std::abs(s_cur) > delta ? s_cur : (bisect > 0 ? delta : -delta);
        f_cur = residual(x_cur);
    }
    return false;
}

inline bool solve_capacity_kkt(const Doubles& lo, const Doubles& hi, const Mask& complete,
                               const Doubles& delay, const Doubles& benefit, const Doubles& quad,
                               const Doubles& cubic, Doubles& x) {
    const int n = lo.size();
    const double lower_sum = numpy_sum(lo);
    bool energy_term = false;
    if (lower_sum > 1.0) return false;
    for (int i = 0; i < n; ++i) {
        if (lo[i] > hi[i]) return false;
        energy_term |= (complete[i] ? quad[i] : cubic[i]) != 0.0;
    }
    if (lower_sum == 1.0) {
        std::copy(lo.begin(), lo.end(), x.begin());
        return true;
    }
    if (!energy_term) return capacity_without_energy(lo, hi, complete, delay, benefit, x);

    enum Branch : unsigned char { Constant, AClosed, ASmooth, BSmooth, Linear };
    Buffer<Branch> branch(n);
    Doubles root(n), zero_dual(n), linear_slopes(n), scratch(n);
    int edge_count = 0;
    double bound = 0.0;
    double max_a_delay = 0.0;
    for (int i = 0; i < n; ++i) {
        branch[i] = Constant;
        if (!complete[i]) bound = std::max(bound, benefit[i]);
        if (hi[i] <= lo[i]) continue;
        if (complete[i] && delay[i] > 0) {
            root[i] = std::sqrt(delay[i]);
            branch[i] = quad[i] > 0 ? ASmooth : AClosed;
            if (branch[i] == ASmooth) zero_dual[i] = numerics::cbrt(delay[i]) / numerics::cbrt(2.0 * quad[i]);
            const double a_bound = delay[i] / lo[i] / lo[i] - 2.0 * quad[i] * lo[i];
            if (std::isfinite(a_bound)) bound = std::max(bound, a_bound);
            max_a_delay = std::max(max_a_delay, delay[i]);
        } else if (!complete[i] && cubic[i] > 0) {
            branch[i] = BSmooth;
            root[i] = std::sqrt(3.0) * std::sqrt(cubic[i]);
        } else if (!complete[i] && cubic[i] == 0.0 && benefit[i] > 0.0) {
            branch[i] = Linear;
            linear_slopes[edge_count++] = benefit[i];
        }
    }
    const auto allocate = [&](double dual) {
        const double root_dual = std::sqrt(dual);
        for (int i = 0; i < n; ++i) {
            switch (branch[i]) {
            case Constant:
                x[i] = lo[i];
                break;
            case Linear:
                x[i] = benefit[i] > dual ? hi[i] : lo[i];
                break;
            case AClosed:
                x[i] = dual == 0.0 ? hi[i] : std::clamp(root[i] / root_dual, lo[i], hi[i]);
                break;
            case ASmooth:
                if (dual == 0.0) {
                    x[i] = std::clamp(zero_dual[i], lo[i], hi[i]);
                } else {
                    const double square_root = root[i] / root_dual;
                    const double upper = std::min(zero_dual[i], square_root);
                    const double a = cube(upper / zero_dual[i]);
                    const double b = sq(upper / square_root);
                    double y = 1.0;
                    for (int iterate = 0; iterate < 5; ++iterate) {
                        y -= ((a * y + b) * y * y - 1.0) / ((3.0 * a * y + 2.0 * b) * y);
                    }
                    x[i] = std::clamp(upper * y, lo[i], hi[i]);
                }
                break;
            case BSmooth:
                x[i] = std::clamp(std::sqrt(std::max(0.0, benefit[i] - dual)) / root[i],
                                  lo[i], hi[i]);
                break;
            }
        }
        return numpy_sum(x) - 1.0;
    };
    double low = 0.0, low_demand = allocate(0.0);
    if (low_demand <= 0.0) return true;
    double high = 0.0, high_demand = 0.0;
    std::sort(linear_slopes.begin(), linear_slopes.begin() + edge_count);
    for (int j = 0; j < edge_count; ++j) {
        const double edge = linear_slopes[j];
        if (j && edge == linear_slopes[j - 1]) continue;
        const double demand = allocate(edge);
        if (demand <= 0.0) {
            Mask ties(n);
            int count = 0;
            for (int i = 0; i < n; ++i) {
                ties[i] = branch[i] == Linear && benefit[i] == edge;
                if (ties[i]) scratch[count++] = hi[i] - lo[i];
            }
            if (demand + numpy_sum(scratch.data(), count) >= 0.0) {
                fill_linear_ties(x, lo, hi, ties);
                return true;
            }
            high = edge;
            high_demand = demand;
            break;
        }
        low = edge;
        low_demand = demand;
    }
    if (high == 0.0) {
        high = std::max({2.0 * std::max(low, bound), max_a_delay,
                         std::numeric_limits<double>::min()});
        high_demand = allocate(high);
        while (high_demand > 0.0 && std::isfinite(high)) {
            high *= 2.0;
            high_demand = allocate(high);
        }
    }
    if (high_demand == 0.0) return true;
    double dual;
    const auto residual = [&](double value) {
        return value == low ? low_demand : allocate(value);
    };
    if (!std::isfinite(high) || !brentq(residual, low, high, dual)) return false;
    allocate(dual);
    trim_capacity(x, lo);
    return true;
}

class CompletionMasks {
public:
    explicit CompletionMasks(int n) : width_(n) {}

    int size() const { return count_; }
    const unsigned char* at(int i) const { return data() + i * width_; }

    void add(const Mask& proposal, const Mask& mandatory) {
        Mask key(width_);
        for (int i = 0; i < width_; ++i) key[i] = proposal[i] && !mandatory[i];
        for (int i = 0; i < count_; ++i) {
            if (std::equal(key.begin(), key.end(), at(i))) return;
        }
        const std::size_t required = static_cast<std::size_t>(count_ + 1) * width_;
        if (required > inline_.size() && storage_.empty()) {
            storage_.resize(required);
            std::copy_n(inline_.begin(), count_ * width_, storage_.begin());
        } else if (!storage_.empty()) {
            storage_.resize(required);
        }
        std::copy(key.begin(), key.end(), data() + count_++ * width_);
    }

private:
    unsigned char* data() { return storage_.empty() ? inline_.data() : storage_.data(); }
    const unsigned char* data() const { return storage_.empty() ? inline_.data() : storage_.data(); }
    int width_;
    int count_ = 0;
    std::array<unsigned char, 64 * 32> inline_;
    std::vector<unsigned char> storage_;
};

inline double dot(const double* a, const double* b, int n) {
    if (n == 0) return 0.0;
    if (numerics::dot64) return numerics::dot64(n, a, 1, b, 1);
    if (numerics::dot32) return numerics::dot32(n, a, 1, b, 1);
    double sum = 0.0;
    for (int i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

}  // namespace kkt

// A false return marks a branch that needs the unchanged Python numerical
// fallback, including the genuinely energy-bound SLSQP path.
inline bool recover_primal(int n_full, const double* L, const double* Q, const double* available,
                           const double* input_seed, const NodeConfig& cfg, double* output) {
    using namespace kkt;
    if (n_full < 0 || !(cfg.capacity > 0 && cfg.future_frequency > 0 && cfg.phi > 0)) return false;
    std::fill_n(output, n_full, 0.0);
    if (cfg.energy_limit == 0.0) return true;

    const bool limited = cfg.energy_limit > 0.0;
    const double tolerance = 1e-10;
    Doubles seed(n_full), minimum_frequency(n_full), left(n_full), age(n_full), energy(n_full);
    Doubles floor(n_full), direction(n_full), raw(n_full), evaluated(n_full);
    Doubles no_service_l(n_full), no_service_q(n_full);
    Buffer<int> active(n_full);
    int n = 0, already_partial = 0;
    for (int i = 0; i < n_full; ++i) {
        if (!std::isfinite(L[i]) || !std::isfinite(Q[i]) ||
            !std::isfinite(available[i]) || !std::isfinite(input_seed[i])) return false;
        minimum_frequency[i] = seed[i] = 0.0;
        if (L[i] <= 1e-6) continue;
        if (available[i] > 0.0) {
            active[n++] = i;
            seed[i] = std::max(0.0, input_seed[i]);
        } else {
            no_service_l[already_partial] = L[i];
            no_service_q[already_partial++] = Q[i];
        }
    }
    if (n == 0) return true;

    const auto metrics = [&](const double* f) {
        node_metrics(n_full, L, f, available, cfg, left.data(), age.data(), energy.data());
    };
    const auto physical_score = [&]() {
        return cfg.queue_weight * dot(Q, left.data(), n_full) +
               cfg.paoi_weight * numpy_sum(age) + cfg.energy_weight * numpy_sum(energy);
    };
    const auto feasible = [&](const double* f) {
        for (int i = 0; i < n_full; ++i) {
            if (!std::isfinite(f[i]) || f[i] < 0.0) return false;
        }
        if (numpy_sum(f, n_full) > cfg.capacity * (1.0 + tolerance)) return false;
        if (!limited) return true;
        metrics(f);
        return numpy_sum(energy) <= cfg.energy_limit * (1.0 + tolerance);
    };

    // Evaluate in real units. Preserve the completion set when moving a
    // roundoff-sized capacity or energy residual back to the feasible side.
    const auto evaluate = [&](const double* f, double& objective) {
        double total = numpy_sum(f, n_full);
        if (!std::isfinite(total) || total > cfg.capacity * (1.0 + tolerance) ||
            *std::min_element(f, f + n_full) < 0.0) return false;
        std::copy_n(f, n_full, evaluated.begin());
        metrics(evaluated.data());
        double used_energy = limited ? numpy_sum(energy) : 0.0;
        if (limited && used_energy > cfg.energy_limit * (1.0 + tolerance)) return false;
        if (total > cfg.capacity || (limited && used_energy > cfg.energy_limit)) {
            for (int i = 0; i < n_full; ++i) {
                floor[i] = std::min(evaluated[i], left[i] == 0.0 && L[i] > 1e-6
                                      ? minimum_frequency[i] : 0.0);
            }
            double floor_total = numpy_sum(floor);
            double floor_energy = 0.0;
            if (limited) {
                metrics(floor.data());
                floor_energy = numpy_sum(energy);
            }
            if (floor_total > cfg.capacity || (limited && floor_energy > cfg.energy_limit)) {
                std::fill(floor.begin(), floor.end(), 0.0);
                floor_total = floor_energy = 0.0;
            }
            if (total > cfg.capacity) {
                int index = 0;
                for (int i = 1; i < n_full; ++i) {
                    if (evaluated[i] - floor[i] > evaluated[index] - floor[index]) index = i;
                }
                const double excess = total - cfg.capacity;
                if (evaluated[index] - floor[index] >= excess + spacing(cfg.capacity)) {
                    evaluated[index] = std::max(floor[index],
                        std::nextafter(evaluated[index] - excess, floor[index]));
                    total = numpy_sum(evaluated);
                    metrics(evaluated.data());
                    used_energy = limited ? numpy_sum(energy) : 0.0;
                }
            }
            if (total > cfg.capacity || (limited && used_energy > cfg.energy_limit)) {
                double high = total > cfg.capacity
                    ? std::min(1.0, (cfg.capacity - floor_total) / (total - floor_total)) : 1.0;
                if (limited && used_energy > cfg.energy_limit) {
                    high = std::min(high, floor_total == 0.0 ? std::sqrt(cfg.energy_limit / used_energy) :
                        (cfg.energy_limit - floor_energy) / (used_energy - floor_energy));
                }
                for (int i = 0; i < n_full; ++i) direction[i] = evaluated[i] - floor[i];
                const auto project = [&](double scale) {
                    for (int i = 0; i < n_full; ++i) evaluated[i] = floor[i] + scale * direction[i];
                    metrics(evaluated.data());
                    return numpy_sum(evaluated) <= cfg.capacity &&
                           (!limited || numpy_sum(energy) <= cfg.energy_limit);
                };
                if (!project(std::nextafter(high, 0.0))) {
                    double low = 0.0;
                    for (int i = 0; i < 52; ++i) {
                        const double middle = (low + high) / 2.0;
                        if (project(middle)) low = middle;
                        else high = middle;
                    }
                    project(low);
                }
            } else {
                // metrics(floor) above can overwrite the score's workspace.
                metrics(evaluated.data());
            }
        }
        objective = physical_score();
        return std::isfinite(objective);
    };

    Doubles l(n), q(n), t(n), threshold(n), minimum_share(n), completion_lower(n);
    Doubles largest_b(n), partial_hi(n), delay(n), quad(n), cubic(n);
    Buffer<int> classifiable(n), order(n);
    Mask mandatory(n), proposed(n), seed_complete(n), complete(n);
    int n_classifiable = 0;
    const double capacity_sq = sq(cfg.capacity);
    const double capacity_cube = std::pow(cfg.capacity, 3.0);
    for (int j = 0; j < n; ++j) {
        const int i = active[j];
        l[j] = L[i];
        q[j] = Q[i];
        t[j] = available[i];
        const double denominator = cfg.capacity * t[j];
        const double residual_margin = 1e-6 + 128.0 * spacing(l[j]);
        threshold[j] = cfg.phi * l[j] / denominator;
        minimum_share[j] = std::max(0.0, l[j] - 1e-6) * cfg.phi / denominator;
        completion_lower[j] = std::max(0.0, l[j] - 1e-6 + 128.0 * spacing(l[j])) *
                              cfg.phi / denominator;
        minimum_frequency[i] = completion_lower[j] * cfg.capacity;
        mandatory[j] = mandatory_partial(l[j], t[j], cfg);
        if (!mandatory[j]) classifiable[n_classifiable++] = j;
        largest_b[j] = limited
            ? std::min(cfg.capacity, numerics::cbrt(cfg.energy_limit / (cfg.kappa * t[j]))) : cfg.capacity;
        partial_hi[j] = cfg.paoi_weight == 0.0 ? threshold[j]
            : std::max(0.0, l[j] - residual_margin) * cfg.phi / denominator;
        delay[j] = cfg.paoi_weight * cfg.phi * l[j] / cfg.capacity;
        quad[j] = cfg.energy_weight * cfg.kappa * cfg.phi * l[j] * capacity_sq;
        cubic[j] = cfg.energy_weight * cfg.kappa * capacity_cube * t[j];
    }

    metrics(output);
    double best_score = physical_score();
    const auto test_candidate = [&](const double* candidate) {
        double score;
        if (!evaluate(candidate, score)) return false;
        if (score < best_score) {
            best_score = score;
            std::copy(evaluated.begin(), evaluated.end(), output);
        }
        return true;
    };
    test_candidate(seed.data());

    CompletionMasks masks(n);
    const auto add = [&](const Mask& mask) { masks.add(mask, mandatory); };
    if (cfg.paoi_weight == 0.0) {
        std::fill(proposed.begin(), proposed.end(), 0);
        add(proposed);
    } else if (n_classifiable <= cfg.enum_limit) {
        std::fill(proposed.begin(), proposed.end(), 0);
        // The Python product varies its last index fastest.
        while (true) {
            add(proposed);
            int i = n_classifiable - 1;
            while (i >= 0 && proposed[classifiable[i]]) proposed[classifiable[i--]] = 0;
            if (i < 0) break;
            proposed[classifiable[i]] = 1;
        }
    } else {
        metrics(seed.data());
        for (int i = 0; i < n; ++i) {
            proposed[i] = seed[active[i]] / cfg.capacity >= threshold[i] * (1.0 - 1e-12);
            seed_complete[i] = left[active[i]] == 0.0;
        }
        add(proposed);
        add(seed_complete);
        std::fill(proposed.begin(), proposed.end(), 0);
        add(proposed);
        for (int i = 0; i < n; ++i) proposed[i] = !mandatory[i];
        add(proposed);

        for (int rule = 0; rule < 2; ++rule) {
            for (int i = 0; i < n; ++i) order[i] = i;
            stable_order(order.data(), n, [&](int i, int j) {
                return rule == 0 ? threshold[i] < threshold[j] : -q[i] * l[i] < -q[j] * l[j];
            });
            std::fill(proposed.begin(), proposed.end(), 0);
            std::fill(raw.begin(), raw.end(), 0.0);
            int selected = 0;
            for (int i : order) {
                if (mandatory[i]) continue;
                raw[active[i]] = minimum_frequency[active[i]];
                if (feasible(raw.data())) {
                    proposed[i] = 1;
                    ++selected;
                } else {
                    raw[active[i]] = 0.0;
                }
            }
            add(proposed);
            int seen = 0;
            for (int i : order) {
                if (proposed[i] && seen++ >= selected / 2) proposed[i] = 0;
            }
            add(proposed);
        }
        std::copy_n(classifiable.begin(), n_classifiable, order.begin());
        const auto uncertainty = [&](int i) {
            return std::abs(seed[active[i]] / cfg.capacity - threshold[i]) / threshold[i];
        };
        stable_order(order.data(), n_classifiable, [&](int i, int j) {
            if (seed_complete[i] != seed_complete[j]) return seed_complete[i] < seed_complete[j];
            return uncertainty(i) < uncertainty(j);
        });
        for (int j = 0; j < std::min(cfg.neighbor_budget, n_classifiable); ++j) {
            const int i = order[j];
            std::copy(seed_complete.begin(), seed_complete.end(), proposed.begin());
            proposed[i] = !proposed[i];
            add(proposed);
        }
    }

    const bool use_bound = cfg.queue_weight >= 0.0 && cfg.paoi_weight >= 0.0 &&
        cfg.energy_weight >= 0.0 && cfg.old_left >= 0.0 &&
        std::all_of(q.begin(), q.end(), [](double value) { return value >= 0.0; });
    const double fixed_left = numpy_sum(no_service_l.data(), already_partial) + cfg.old_left;
    const double fixed_queue = dot(no_service_q.data(), no_service_l.data(), already_partial);
    Doubles lo(n), hi(n), solved(n), benefit(n), branch_energy(n);
    Doubles ages_a(n), shares_a(n), energy_a(n), l_b(n), q_b(n), benefit_b(n), upper_b(n);
    Doubles boundary(n_full);
    const auto normalized_energy = [&](const Doubles& x) {
        for (int i = 0; i < n; ++i) {
            branch_energy[i] = cfg.kappa * (complete[i]
                ? cfg.phi * l[i] * capacity_sq * sq(x[i]) : capacity_cube * t[i] * cube(x[i]));
        }
        return numpy_sum(branch_energy);
    };

    const int original_masks = masks.size();
    for (int mask_index = 0; mask_index < masks.size(); ++mask_index) {
        std::copy_n(masks.at(mask_index), n, complete.begin());
        bool valid = true;
        int na = 0, nb = 0;
        for (int i = 0; i < n; ++i) {
            lo[i] = complete[i] ? completion_lower[i] : 0.0;
            hi[i] = complete[i] ? 1.0 : std::min(partial_hi[i], 1.0);
            valid &= lo[i] <= hi[i];
            if (complete[i]) {
                ages_a[na] = (cfg.tau - t[i]) + cfg.phi * l[i] / cfg.capacity;
                shares_a[na] = minimum_share[i];
                energy_a[na++] = l[i] * sq(minimum_share[i] * cfg.capacity);
            } else {
                l_b[nb] = l[i];
                q_b[nb] = q[i];
                // Store the active index for the queue and energy-cap terms.
                order[nb++] = i;
            }
        }
        if (!valid || numpy_sum(lo) > 1.0) continue;
        const int incomplete = already_partial + nb;
        if (use_bound && fixed_left >= 0.0) {
            const double complete_age = numpy_sum(ages_a.data(), na);
            const double future_age = incomplete * (cfg.tau + cfg.w * cfg.phi *
                   (fixed_left + numpy_sum(l_b.data(), nb)) / cfg.future_frequency);
            const double queue_lower = fixed_queue + dot(q_b.data(), l_b.data(), nb);
            const double energy_lower = cfg.kappa * cfg.phi * numpy_sum(energy_a.data(), na);
            for (int j = 0; j < nb; ++j) {
                const int i = order[j];
                benefit_b[j] = (cfg.queue_weight * q[i] + cfg.paoi_weight * incomplete *
                    cfg.w * cfg.phi / cfg.future_frequency) * cfg.capacity * t[i] / cfg.phi;
                upper_b[j] = std::min(std::min(1.0, minimum_share[i]), largest_b[i] / cfg.capacity);
            }
            for (int j = 0; j < nb; ++j) order[j] = j;
            stable_order(order.data(), nb, [&](int i, int j) { return benefit_b[i] > benefit_b[j]; });
            double remaining = std::max(0.0, 1.0 - numpy_sum(shares_a.data(), na));
            double max_benefit = 0.0;
            for (int j = 0; j < nb; ++j) {
                const int i = order[j];
                const double amount = std::min(remaining, upper_b[i]);
                max_benefit += benefit_b[i] * amount;
                remaining -= amount;
            }
            const double lower_bound = cfg.queue_weight * queue_lower +
                cfg.paoi_weight * (complete_age + future_age) + cfg.energy_weight * energy_lower - max_benefit;
            if (lower_bound >= best_score) continue;
        }
        if (limited && normalized_energy(lo) > cfg.energy_limit * (1.0 + 1e-12)) continue;
        for (int i = 0; i < n; ++i) {
            benefit[i] = (cfg.queue_weight * q[i] / cfg.phi + cfg.paoi_weight * incomplete *
                          cfg.w / cfg.future_frequency) * cfg.capacity * t[i];
        }
        if (!solve_capacity_kkt(lo, hi, complete, delay, benefit, quad, cubic, solved)) return false;
        if (limited && normalized_energy(solved) > cfg.energy_limit) return false;

        for (const Doubles* x : {&lo, &solved}) {
            std::fill(raw.begin(), raw.end(), 0.0);
            for (int i = 0; i < n; ++i) raw[active[i]] = std::max(0.0, (*x)[i]) * cfg.capacity;
            if (!test_candidate(raw.data())) continue;
            bool touching = false;
            std::copy(raw.begin(), raw.end(), boundary.begin());
            for (int i = 0; i < n; ++i) {
                const bool near = !complete[i] && (*x)[i] >= hi[i] - 1e-10 &&
                                  completion_lower[i] <= 1.0;
                if (near) boundary[active[i]] = minimum_frequency[active[i]];
                touching |= near;
                proposed[i] = complete[i] || near;
            }
            if (touching && test_candidate(boundary.data()) && mask_index < original_masks) add(proposed);
        }
    }
    if (numpy_sum(output, n_full) > cfg.capacity) return false;
    if (limited) {
        metrics(output);
        if (numpy_sum(energy) > cfg.energy_limit) return false;
    }
    return true;
}

}  // namespace lda
