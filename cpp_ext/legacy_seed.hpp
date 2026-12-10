#pragma once

// Independent, deterministic ports of the legacy station and satellite dual
// searches. These are the seeds consumed by coupled_kkt.hpp, so the order of
// arithmetic, ties, and feasibility comparisons matters.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

#include "coupled_kkt.hpp"

namespace lda {

struct SeedConfig {
    double capacity, kappa, phi, tau, w;
    double queue_weight, paoi_weight, energy_weight, energy_limit, future_frequency;
    int newton_iterations;
};

namespace legacy_seed_detail {

constexpr double inf = std::numeric_limits<double>::infinity();
constexpr int inline_users = 32;

template <typename T>
class Buffer {
public:
    explicit Buffer(int n) {
        if (n > inline_users) {
            large_.resize(static_cast<std::size_t>(n));
        }
    }

    T* data() { return large_.empty() ? small_.data() : large_.data(); }

private:
    std::array<T, inline_users> small_;
    std::vector<T> large_;
};

struct Task {
    double load, queue, time, threshold;
    double cubic, constant, benefit;
    double partial_base, partial_time_denominator;
    bool valid;
};

inline double cubic_root(double a, double b, double d, int iterations) {
    if (std::abs(a) < 1e-25) {
        if (std::abs(b) < 1e-25) {
            return d < 0.0 ? inf : 0.0;
        }
        return std::sqrt(std::max(0.0, -d / b));
    }
    double x = numerics::pow(-d / a, 1.0 / 3.0);
    if (b > 1e-20) {
        x = std::min(x, std::sqrt(std::max(0.0, -d / b)));
    }
    for (int k = 0; k < iterations; ++k) {
        const double x2 = x * x;
        const double x3 = x2 * x;
        const double fx = a * x3 + b * x2 + d;
        const double dfx = 3.0 * a * x2 + 2.0 * b * x;
        if (std::abs(dfx) <= 1e-15) {
            break;
        }
        const double x_new = x - fx / std::abs(dfx);
        if (std::abs(x_new - x) < 1e-6) {
            x = x_new;
            break;
        }
        x = x_new;
    }
    return std::max(0.0, x);
}

inline double choose(const Task& task, double resource_dual, double energy_dual,
                     double cubic, double partial_value, const SeedConfig& cfg) {
    if (!task.valid) {
        return 0.0;
    }
    const double partial = std::clamp(
        std::min(partial_value > 0.0 ? std::sqrt(partial_value) : 0.0, task.threshold),
        0.0, cfg.capacity);
    if (task.threshold > cfg.capacity) {
        return partial;
    }
    const double complete = std::clamp(
        std::max(cubic_root(cubic, resource_dual, task.constant, cfg.newton_iterations),
                 task.threshold),
        0.0, cfg.capacity);

    const double leftover = std::max(0.0, task.load - partial * task.time / cfg.phi);
    const double score_partial = cfg.queue_weight * task.queue * leftover
        + cfg.paoi_weight * (cfg.tau + cfg.w * cfg.phi * leftover / cfg.future_frequency)
        + energy_dual * cfg.kappa * numerics::cube(partial) * task.time
        + resource_dual * partial;
    const double completion_time = complete > 1e-20 ? cfg.phi * task.load / complete : inf;
    const double score_complete = cfg.paoi_weight * (cfg.tau - task.time + completion_time)
        + energy_dual * cfg.kappa * cfg.phi * (complete * complete) * task.load
        + resource_dual * complete;
    return score_complete < score_partial ? complete : partial;
}

// NumPy's bincount accumulates weights in the supplied order, unlike np.sum.
template <typename Allocate>
inline double capacity_trial(int n, double dual, const Allocate& allocate, double* out) {
    double total = 0.0;
    for (int j = 0; j < n; ++j) {
        out[j] = allocate(j, dual);
        total += out[j];
    }
    return total;
}

template <typename Allocate>
inline bool capacity_bisection(int n, double& low, double& high, double floor,
                               const Allocate& allocate, double capacity,
                               double* out, double* trial) {
    double total = capacity_trial(n, high, allocate, out);
    for (int k = 0; total > capacity; ++k) {
        if (k == 79) {
            return false;
        }
        low = high;
        high *= 2.0;
        total = capacity_trial(n, high, allocate, out);
    }
    for (int k = 0; k < 60; ++k) {
        const double mid = std::max((low + high) / 2.0, floor);
        if (mid == low || mid == high) {
            break;
        }
        if (capacity_trial(n, mid, allocate, trial) > capacity) {
            low = mid;
        } else {
            high = mid;
            std::copy_n(trial, n, out);
        }
    }
    return true;
}

inline bool bs_row(int n, const double* load, const double* queue, double debt,
                   const double* transfer, double old_occupied, const SeedConfig& cfg,
                   Task* tasks, double* out, double* trial, double* dual) {
    const double energy_dual = std::max(debt * cfg.energy_weight, 1e-12);
    const double denominator = 3.0 * energy_dual * cfg.kappa;
    const double future_benefit = cfg.paoi_weight * cfg.w / cfg.capacity;
    int valid = 0;
    double lower = 0.0, upper = 0.0;
    for (int j = 0; j < n; ++j) {
        const double available = cfg.tau - std::max(transfer[j], old_occupied);
        const double benefit = cfg.queue_weight * queue[j] / cfg.phi + future_benefit;
        const bool eligible = load[j] > 1e-6 && available > 1e-6;
        tasks[j] = {load[j], queue[j], available, eligible ? cfg.phi * load[j] / available : inf,
                    2.0 * energy_dual * cfg.kappa * cfg.phi * load[j],
                    -cfg.paoi_weight * cfg.phi * load[j], benefit,
                    benefit / denominator, denominator * available, eligible};
        upper = std::max(upper, benefit * cfg.tau);
        valid += eligible;
    }
    upper = std::max(upper * 1.01, 1e-18);
    constexpr double minimum_dual = 1e-20;
    const auto allocate = [&](int j, double lambda) {
        const Task& task = tasks[j];
        if (!task.valid) {
            return 0.0;
        }
        return choose(task, lambda, energy_dual, task.cubic,
                      task.partial_base - lambda / task.partial_time_denominator, cfg);
    };
    if (valid <= 1) {
        upper = std::max(std::ldexp(upper, -60), minimum_dual);
        capacity_trial(n, upper, allocate, out);
    } else if (!capacity_bisection(n, lower, upper, minimum_dual, allocate,
                                   cfg.capacity, out, trial)) {
        return false;
    }
    if (dual) {
        *dual = (lower + upper) / 2.0;
    }
    return true;
}

inline bool leo_row(int n, const double* load, const double* queue, const double* avail,
                    const SeedConfig& cfg, Task* tasks, double* out, double* capacity_trial_out,
                    double* energy_trial_out) {
    const double future_benefit = cfg.paoi_weight * cfg.w / cfg.future_frequency;
    int valid = 0;
    double energy_dual_max = 0.0, capacity_dual_max = 0.0;
    for (int j = 0; j < n; ++j) {
        const bool eligible = load[j] > 1e-6 && avail[j] > 1e-6;
        const double threshold = eligible ? cfg.phi * load[j] / avail[j] : 1e14;
        const double benefit = cfg.queue_weight * queue[j] / cfg.phi + future_benefit;
        tasks[j] = {load[j], queue[j], avail[j], threshold,
                    2.0 * cfg.kappa * cfg.phi * load[j], -cfg.paoi_weight * cfg.phi * load[j],
                    benefit, 0.0, 0.0, eligible};
        if (eligible) {
            energy_dual_max = std::max(
                energy_dual_max, cfg.paoi_weight / (2.0 * cfg.kappa * numerics::cube(threshold) + 1e-20));
            capacity_dual_max = std::max(capacity_dual_max, benefit * avail[j]);
            ++valid;
        }
    }
    if (valid == 0) {
        std::fill_n(out, n, 0.0);
        return true;
    }
    const double mu_max = std::max(capacity_dual_max * 2.0, 1e-18);
    const auto capacity = [&](double nu, double* output) {
        const double denominator = 3.0 * cfg.kappa * nu;
        const auto allocate = [&](int j, double mu) {
            const Task& task = tasks[j];
            if (!task.valid) {
                return 0.0;
            }
            return choose(task, mu, nu, task.cubic * nu,
                          task.benefit / denominator - mu / (denominator * task.time), cfg);
        };
        if (valid <= 1) {
            capacity_trial(n, std::ldexp(mu_max, -60), allocate, output);
            return true;
        }
        double low = 0.0, high = mu_max;
        return capacity_bisection(n, low, high, 0.0, allocate, cfg.capacity,
                                  output, capacity_trial_out);
    };

    const auto energy = [&](const double* allocation) {
        double total = 0.0;
        for (int j = 0; j < n; ++j) {
            const Task& task = tasks[j];
            if (task.valid) {
                const double frequency = allocation[j];
                const double processed = std::min(task.load, frequency * task.time / cfg.phi);
                total += cfg.kappa * cfg.phi * (frequency * frequency) * processed;
            }
        }
        return total;
    };

    constexpr double floor = 1e-15;
    if (!capacity(floor, out)) {
        return false;
    }
    if (energy(out) <= cfg.energy_limit * (1.0 + 1e-10)) {
        return true;
    }
    double low = 0.0, high = std::max(std::clamp(energy_dual_max * 2.0, 1e-12, 1e10), floor);
    if (!capacity(high, out)) {
        return false;
    }
    for (int k = 0; energy(out) > cfg.energy_limit; ++k) {
        if (k == 79) {
            return false;
        }
        low = high;
        high *= 2.0;
        if (!capacity(high, out)) {
            return false;
        }
    }
    for (int k = 0; k < 30; ++k) {
        const double mid = std::max((low + high) / 2.0, floor);
        if (mid == low || mid == high) {
            break;
        }
        if (!capacity(mid, energy_trial_out)) {
            return false;
        }
        if (energy(energy_trial_out) > cfg.energy_limit) {
            low = mid;
        } else {
            high = mid;
            std::copy_n(energy_trial_out, n, out);
        }
    }
    return true;
}

}  // namespace legacy_seed_detail

inline bool legacy_bs_seed_batch(int n, int rows, const double* load, const double* queue,
                                 const double* debt, const double* transfer,
                                 const double* old_occupied, const SeedConfig& cfg,
                                 double* output, double* duals) {
    using namespace legacy_seed_detail;
    if (n <= 0 || rows < 0) {
        return false;
    }
    Buffer<Task> tasks(n);
    Buffer<double> trial(n);
    for (int row = 0; row < rows; ++row) {
        const std::size_t offset = static_cast<std::size_t>(row) * n;
        if (!bs_row(n, load + offset, queue + offset, debt[row], transfer + offset,
                    old_occupied[row], cfg, tasks.data(), output + offset, trial.data(),
                    duals ? duals + row : nullptr)) {
            return false;
        }
    }
    return true;
}

inline bool legacy_leo_seed_batch(int n, int rows, const double* load, const double* shared_queue,
                                  const double* available, const SeedConfig& cfg, double* output) {
    using namespace legacy_seed_detail;
    if (n <= 0 || rows < 0) {
        return false;
    }
    Buffer<Task> tasks(n);
    Buffer<double> trial(n), frequency(n);
    for (int row = 0; row < rows; ++row) {
        const std::size_t offset = static_cast<std::size_t>(row) * n;
        if (!leo_row(n, load + offset, shared_queue, available + offset, cfg,
                     tasks.data(), output + offset, trial.data(), frequency.data())) {
            return false;
        }
    }
    return true;
}
}  // namespace lda
