#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace lda {

template <class T, std::size_t Inline>
class HybridBuffer {
    std::array<T, Inline> local_{};
    std::vector<T> overflow_;

public:
    explicit HybridBuffer(std::size_t size = 0) {
        // Integer indexing below always uses the caller's validated dimensions.
        if (size > Inline) {
            overflow_.resize(size);
        }
    }

    T* data() { return overflow_.empty() ? local_.data() : overflow_.data(); }
    const T* data() const { return overflow_.empty() ? local_.data() : overflow_.data(); }
    T& operator[](std::size_t index) { return data()[index]; }
    const T& operator[](std::size_t index) const { return data()[index]; }
};

struct FrameInput {
    int stations, users, budget;
    std::int64_t frame;
    double forecast;
    double phi, tau, w, f_ue, f_bs, f_sat, kappa_bs, kappa_sat, e_bs, e_sat, q_ref;
    double queue_weight, paoi_weight, energy_weight, sat_future_frequency;
    const double *workload, *logits, *queue_bs, *queue_sat, *debt, *bs_time, *sat_rate;
    const double *propagation, *old_occupied, *old_bs_processed, *old_bs_residual;
    const double *old_bs_energy, *old_sat_processed, *bs_solver_old_left;
    const std::int64_t* commitments;
    const std::uint8_t *local, *bs_ok, *sat_ok;
    bool cache_enabled, trace_allocations;
};

enum class FrameStatus { ok, bs_fallback, leo_fallback, physical_error };
enum class Move { prefix, flip, swap };

struct TraceEntry {
    Move move = Move::prefix;
    int parent = -1;
    int incumbent = -1;
    int optional_k = 0;
    bool accepted = false;
    double score = 0.0;
};

struct FrameResult {
    static constexpr int max_budget = 16;
    static constexpr int neighbor_wave = 10;
    FrameStatus status = FrameStatus::ok;
    int n, used = 0, first = -1, winner = -1, rounds = 0, prefix_count = 0;
    int mandatory = 0, available = 0, forecast_optional_k = 0, successful_moves = 0;
    int bs_hits = 0, bs_misses = 0, bs_requested = 0, bs_coalesced = 0;
    std::array<TraceEntry, max_budget> path{};
    std::array<int, max_budget> batch_sizes{};
    std::array<double, max_budget> batch_ms{}, batch_best{};
    std::array<int, 5> prefix_sizes{};
    HybridBuffer<int, 64> ranking, station_order, add_order, drop_order, station_optional_counts;
    HybridBuffer<std::uint8_t, 1024> masks;
    HybridBuffer<std::uint8_t, 64> eligible, forced;
    HybridBuffer<double, 64> pressure, bs_frequency, sat_frequency;
    HybridBuffer<double, 0> trace_bs_frequency, trace_sat_frequency;
    double bs_ms = 0.0, leo_ms = 0.0, search_ms = 0.0, total_ms = 0.0;

    FrameResult(int count, int stations, int budget, bool trace)
        : n(count), ranking(count), station_order(stations), add_order(count), drop_order(count),
          station_optional_counts(stations), masks(count * budget), eligible(count),
          forced(count), pressure(count), bs_frequency(count), sat_frequency(count),
          trace_bs_frequency(trace ? count * budget : 0), trace_sat_frequency(trace ? count * budget : 0) {}

    std::uint8_t* mask(int index) { return masks.data() + index * n; }
    const std::uint8_t* mask(int index) const { return masks.data() + index * n; }
};

namespace hybrid_detail {

using Clock = std::chrono::steady_clock;

inline double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// NumPy uses an eight-accumulator pairwise reduction on contiguous arrays.
template <class T, class Value>
inline T numpy_sum(int start, int count, const Value& value) {
    if (count < 8) {
        T sum = -T(0.0);
        for (int i = 0; i < count; ++i) {
            sum += value(start + i);
        }
        return sum;
    }
    if (count <= 128) {
        T block[8];
        for (int lane = 0; lane < 8; ++lane) {
            block[lane] = value(start + lane);
        }
        const int stop = count - count % 8;
        for (int i = 8; i < stop; i += 8) {
            for (int lane = 0; lane < 8; ++lane) {
                block[lane] += value(start + i + lane);
            }
        }
        T sum = ((block[0] + block[1]) + (block[2] + block[3]))
                + ((block[4] + block[5]) + (block[6] + block[7]));
        for (int i = stop; i < count; ++i) {
            sum += value(start + i);
        }
        return sum;
    }
    const int half = (count / 2) & ~7;
    return numpy_sum<T>(start, half, value) + numpy_sum<T>(start + half, count - half, value);
}

inline double sum(const double* data, int count) {
    return numpy_sum<double>(0, count, [data](int i) { return data[i]; });
}

inline int index_of_nearest_prefix(double forecast, int mandatory, int available) {
    const double optional = std::nearbyint(forecast) - mandatory;
    return static_cast<int>(std::min<double>(available, std::max(0.0, optional)));
}

inline void build_order(const FrameInput& in, FrameResult& out, std::uint8_t* base,
                        double* sat_upload) {
    const int n = out.n;
    HybridBuffer<double, 64> add_priority(n), drop_priority(n);
    for (int u = 0; u < n; ++u) {
        if (in.local[u] > 1 || !std::isfinite(in.workload[u]) || in.workload[u] < 0.0
                || !std::isfinite(in.logits[u])) {
            throw std::invalid_argument("hybrid frame requires binary local routes and finite workload/logits");
        }
        const bool bs = in.bs_ok == nullptr || in.bs_ok[u];
        const bool sat = in.sat_ok == nullptr || in.sat_ok[u];
        const bool offload = !in.local[u] && in.workload[u] > 0.0;
        if (offload && !bs && !sat) {
            throw std::invalid_argument("nonlocal task has no available offload link");
        }
        out.eligible[u] = offload && sat;
        out.forced[u] = out.eligible[u] && !bs;
        out.mandatory += out.forced[u];
        base[u] = !in.local[u] && !out.forced[u];
        const int station = u / in.users;
        const double upload = in.sat_rate[u] > 0.0 ? in.workload[u] / in.sat_rate[u] : 0.0;
        sat_upload[u] = upload;
        out.pressure[u] = std::log1p(in.queue_bs[u] / in.q_ref) - std::log1p(in.queue_sat[u] / in.q_ref)
            + std::log1p(in.debt[station] / in.e_bs)
            + (std::max(in.bs_time[u], in.old_occupied[station]) - (upload + in.propagation[u])) / in.tau;
        if (!std::isfinite(out.pressure[u])) {
            throw std::invalid_argument("queue and transmission state must produce finite pressure");
        }
        if (out.eligible[u] && bs) {
            out.ranking[out.available++] = u;
            const int index = station * in.users + out.station_optional_counts[station]++;
            out.add_order[index] = out.drop_order[index] = u;
            const double uncertainty = 1.0 / (1.0 + std::abs(in.logits[u]));
            const double bounded = std::tanh(out.pressure[u]);
            add_priority[u] = uncertainty + bounded;
            drop_priority[u] = uncertainty - bounded;
        }
    }

    auto compare = [](const double* scores, int a, int b) {
        return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
    };
    std::sort(out.ranking.data(), out.ranking.data() + out.available,
              [&](int a, int b) { return compare(in.logits, a, b); });
    for (int i = 0; i < in.stations; ++i) {
        out.station_order[i] = i;
        const int base_index = i * in.users, count = out.station_optional_counts[i];
        std::sort(out.add_order.data() + base_index, out.add_order.data() + base_index + count,
                  [&](int a, int b) { return compare(add_priority.data(), a, b); });
        std::sort(out.drop_order.data() + base_index, out.drop_order.data() + base_index + count,
                  [&](int a, int b) { return compare(drop_priority.data(), a, b); });
    }
    const int phase = static_cast<int>(in.frame % in.stations);
    std::sort(out.station_order.data(), out.station_order.data() + in.stations, [&](int a, int b) {
        if (in.commitments[a] != in.commitments[b]) {
            return in.commitments[a] < in.commitments[b];
        }
        return (a - phase + in.stations) % in.stations < (b - phase + in.stations) % in.stations;
    });
}

inline int neighbors(const FrameInput& in, FrameResult& out, int origin_index, bool swaps_first) {
    const int n = out.n;
    const int stations = in.stations, users = in.users;
    const int room = std::min(FrameResult::neighbor_wave, in.budget - out.used);
    const std::uint8_t* origin = out.mask(origin_index);
    HybridBuffer<int, 64> adds(n), drops(n), outgoing(n), flips(n);
    HybridBuffer<int, 16> n_add(stations), n_drop(stations), swap_add(stations), swap_drop(stations);
    int max_depth = 0;
    for (int i = 0; i < stations; ++i) {
        const int offset = i * users;
        for (int j = 0; j < out.station_optional_counts[i]; ++j) {
            const int add = out.add_order[offset + j], drop = out.drop_order[offset + j];
            if (origin[add]) {
                adds[offset + n_add[i]++] = add;
            }
            if (!origin[drop]) {
                drops[offset + n_drop[i]++] = drop;
            }
        }
        max_depth = std::max(max_depth, std::max(n_add[i], n_drop[i]));
    }

    // Concatenate per-station alternating add/drop sequences, in interleaved
    // station order. When one sequence ends, its remaining peer fills the tail.
    const HybridBuffer<int, 64>& left = swaps_first ? drops : adds;
    const HybridBuffer<int, 64>& right = swaps_first ? adds : drops;
    const HybridBuffer<int, 16>& nl = swaps_first ? n_drop : n_add;
    const HybridBuffer<int, 16>& nr = swaps_first ? n_add : n_drop;
    int n_outgoing = 0;
    int n_flip = 0;
    for (int layer = 0; layer < max_depth; ++layer) {
        for (int place = 0; place < stations; ++place) {
            const int i = out.station_order[place];
            if (layer < n_drop[i]) {
                outgoing[n_outgoing++] = drops[i * users + layer];
            }
        }
    }
    for (int layer = 0; layer < users; ++layer) {
        for (int place = 0; place < stations; ++place) {
            const int i = out.station_order[place];
            const int common = std::min(nl[i], nr[i]);
            const int offset = i * users;
            if (layer < 2 * common) {
                flips[n_flip++] = (layer % 2 ? right : left)[offset + layer / 2];
            } else if (layer < nl[i] + nr[i]) {
                flips[n_flip++] = (nl[i] > nr[i] ? left : right)[offset + layer - common];
            }
        }
    }

    int n_moves = 0;
    auto add_candidate = [&](int a, int b, Move move) {
        auto* mask = out.mask(out.used + n_moves);
        std::memcpy(mask, origin, n);
        mask[a] ^= 1;
        if (b >= 0) {
            mask[b] ^= 1;
        }
        for (int previous = 0; previous < out.used + n_moves; ++previous) {
            if (std::memcmp(mask, out.mask(previous), n) == 0) {
                return;
            }
        }
        out.path[out.used + n_moves].move = move;
        ++n_moves;
    };

    int flip_index = 0, station_cursor = 0;
    bool swaps_remaining = true;
    auto next_swap = [&]() {
        for (int tries = 0; tries < stations; ++tries) {
            const int i = out.station_order[station_cursor];
            station_cursor = (station_cursor + 1) % stations;
            while (swap_add[i] < n_add[i] && n_outgoing > 0) {
                const int a = adds[i * users + swap_add[i]];
                const int b = outgoing[swap_drop[i]++];
                if (swap_drop[i] == n_outgoing) {
                    swap_drop[i] = 0;
                    ++swap_add[i];
                }
                if (b / users != i) {
                    add_candidate(a, b, Move::swap);
                    return true;
                }
            }
        }
        return false;
    };

    auto offer_swap = [&]() {
        if (swaps_remaining && n_moves < room) {
            swaps_remaining = next_swap();
        }
    };
    auto offer_flip = [&]() {
        if (flip_index < n_flip && n_moves < room) {
            add_candidate(flips[flip_index++], -1, Move::flip);
        }
    };
    while (n_moves < room && (swaps_remaining || flip_index < n_flip)) {
        if (swaps_first) {
            offer_swap();
            offer_flip();
        } else {
            offer_flip();
            offer_swap();
        }
    }
    return n_moves;
}

inline int optional_cardinality(const FrameResult& out, const std::uint8_t* mask) {
    int result = 0;
    for (int i = 0; i < out.available; ++i) {
        result += mask[out.ranking[i]] == 0;
    }
    return result;
}

inline double paoi_node(const FrameInput& in, double load, double proc, double f, double available,
                        double future) {
    if (load <= 0.0) {
        return 0.0;
    }
    const double left = std::max(0.0, load - proc);
    if (left > 1e-6) {
        return future;
    }
    return in.tau - available + (f > 0.0 ? in.phi * load / f : 0.0);
}

inline double exact_score(const FrameInput& in, const std::uint8_t* mask, const double* bs,
                          const double* sat, const double* sat_available, bool& physical_ok) {
    const int n = in.stations * in.users;
    HybridBuffer<double, 64> bs_age(n), sat_left(n), sat_proc(n), bs_left(n), bs_proc(n), sat_energy(n);
    HybridBuffer<long double, 64> queue_bs_drift(n), queue_sat_drift(n);
    HybridBuffer<long double, 16> debt_drift(in.stations);
    for (int u = 0; u < n; ++u) {
        const double load = !in.local[u] && !mask[u] ? in.workload[u] : 0.0;
        const double processed = std::min(load, sat[u] * sat_available[u] / in.phi);
        sat_proc[u] = processed;
        const double left = load - processed;
        sat_left[u] = left > 1e-6 ? left : 0.0;
        sat_energy[u] = ((in.kappa_sat * in.phi) * (sat[u] * sat[u])) * processed;
        const long double before = in.queue_sat[u];
        const long double after = std::max(0.0, in.queue_sat[u] + (left - in.old_sat_processed[u]));
        queue_sat_drift[u] = (after - before) * (after + before);
    }
    const double sat_future = in.tau + ((in.w * in.phi) * sum(sat_left.data(), n)) / in.sat_future_frequency;
    if (sum(sat, n) > in.f_sat || sum(sat_energy.data(), n) > in.e_sat) {
        physical_ok = false;
        return 0.0;
    }
    for (int i = 0; i < in.stations; ++i) {
        const int start = i * in.users;
        const int end = start + in.users;
        if (sum(bs + start, in.users) > in.f_bs) {
            physical_ok = false;
            return 0.0;
        }
        for (int u = start; u < end; ++u) {
            const double load = !in.local[u] && mask[u] ? in.workload[u] : 0.0;
            const double bs_time = !in.local[u] && mask[u] ? in.bs_time[u] : 0.0;
            const double available = std::max(0.0, in.tau - std::max(bs_time, in.old_occupied[i]));
            const double processed = std::min(load, bs[u] * available / in.phi);
            bs_proc[u] = processed;
            const double left = load - processed;
            bs_left[u] = left > 1e-6 ? left : 0.0;
            const long double before = in.queue_bs[u];
            const long double after = std::max(0.0, in.queue_bs[u] + (left - in.old_bs_processed[u]));
            queue_bs_drift[u] = (after - before) * (after + before);
        }
        const auto new_energy = numpy_sum<double>(start, in.users, [&](int u) {
            return ((in.kappa_bs * in.phi) * (bs[u] * bs[u])) * bs_proc[u];
        });
        const double old_left = sum(in.old_bs_residual + start, in.users);
        const double future = in.tau + ((in.w * in.phi) * (old_left + sum(bs_left.data() + start, in.users))) / in.f_bs;
        const long double before = in.debt[i];
        const double delta_energy = (new_energy + in.old_bs_energy[i]) - in.e_bs;
        const long double after = std::max(0.0, in.debt[i] + delta_energy);
        debt_drift[i] = (after - before) * (after + before);
        for (int u = start; u < end; ++u) {
            const double load = !in.local[u] && mask[u] ? in.workload[u] : 0.0;
            const double bs_time = !in.local[u] && mask[u] ? in.bs_time[u] : 0.0;
            const double available = std::max(0.0, in.tau - std::max(bs_time, in.old_occupied[i]));
            bs_age[u] = paoi_node(in, load, bs_proc[u], bs[u], available, future);
        }
    }
    const double penalty = in.paoi_weight * numpy_sum<double>(0, n, [&](int u) {
        const double sat_load = !in.local[u] && !mask[u] ? in.workload[u] : 0.0;
        const double sat_age = paoi_node(in, sat_load, sat_proc[u], sat[u], sat_available[u], sat_future);
        const double local_age = in.local[u] ? in.phi * in.workload[u] / in.f_ue : 0.0;
        return (bs_age[u] + sat_age) + local_age;
    });
    const long double queue = numpy_sum<long double>(0, n, [&](int u) { return queue_bs_drift[u]; })
                            + numpy_sum<long double>(0, n, [&](int u) { return queue_sat_drift[u]; });
    const long double energy = numpy_sum<long double>(
        0, in.stations, [&](int i) { return debt_drift[i]; });
    const double drift = static_cast<double>(0.5L * (static_cast<long double>(in.queue_weight) * queue
                                                   + static_cast<long double>(in.energy_weight) * energy));
    return drift + penalty;
}

struct CacheRow {
    int station = 0;
    int candidate = 0;
};

inline bool same_number(double a, double b) {
    // The scalar key fields are Python floats, which alias signed zero.
    return a == b;
}

inline bool same_bs_key(const FrameInput& in, const FrameResult& out, CacheRow a, CacheRow b) {
    const int users = in.users, offset_a = a.station * users, offset_b = b.station * users;
    if (!same_number(in.debt[a.station], in.debt[b.station])
            || !same_number(in.old_occupied[a.station], in.old_occupied[b.station])
            || !same_number(in.bs_solver_old_left[a.station], in.bs_solver_old_left[b.station])
            || std::memcmp(in.queue_bs + offset_a, in.queue_bs + offset_b, users * sizeof(double))) {
        return false;
    }
    const std::uint8_t* am = out.mask(a.candidate);
    const std::uint8_t* bm = out.mask(b.candidate);
    if (a.station == b.station && std::memcmp(am + offset_a, bm + offset_b, users) == 0) {
        return true;
    }
    for (int j = 0; j < users; ++j) {
        const int au = offset_a + j, bu = offset_b + j;
        const bool ar = !in.local[au] && am[au], br = !in.local[bu] && bm[bu];
        const double al = ar ? in.workload[au] : 0.0, bl = br ? in.workload[bu] : 0.0;
        const double at = ar ? in.bs_time[au] : 0.0, bt = br ? in.bs_time[bu] : 0.0;
        if (std::memcmp(&al, &bl, sizeof(double)) || std::memcmp(&at, &bt, sizeof(double))) {
            return false;
        }
    }
    return true;
}

inline void copy_winner(FrameResult& out, int index, const double* fbs, const double* fsat) {
    out.winner = index;
    std::copy_n(fbs, out.n, out.bs_frequency.data());
    std::copy_n(fsat, out.n, out.sat_frequency.data());
}

} // namespace hybrid_detail

// BSSolver receives only unique frame-station cache misses, in Python's
// first-seen order. LEOSolver receives every candidate in the current wave.
template <class BSSolver, class LEOSolver>
FrameResult select_action_hybrid_cpp(const FrameInput& in, BSSolver&& solve_bs, LEOSolver&& solve_leo) {
    using namespace hybrid_detail;
    if (in.stations <= 0 || in.users <= 0 || in.budget <= 0 || in.budget > FrameResult::max_budget
            || in.stations > std::numeric_limits<int>::max() / in.users / FrameResult::max_budget
            || in.frame < 0 || !std::isfinite(in.forecast)) {
        throw std::invalid_argument("invalid hybrid dimensions, budget, or forecast");
    }
    const auto start = Clock::now();
    const int n = in.stations * in.users;
    FrameResult out(n, in.stations, in.budget, in.trace_allocations);
    HybridBuffer<std::uint8_t, 64> base(n);
    HybridBuffer<double, 64> sat_upload(n);
    build_order(in, out, base.data(), sat_upload.data());
    const int k = out.forecast_optional_k = index_of_nearest_prefix(in.forecast, out.mandatory, out.available);
    for (int size : {0, k - 1, k, k + 1, k + 2}) {
        size = std::min(out.available, std::max(0, size));
        if (std::find(out.prefix_sizes.begin(), out.prefix_sizes.begin() + out.prefix_count, size)
                    == out.prefix_sizes.begin() + out.prefix_count && out.prefix_count < in.budget) {
            auto* mask = out.mask(out.prefix_count);
            std::memcpy(mask, base.data(), n);
            for (int rank = 0; rank < size; ++rank) {
                mask[out.ranking[rank]] = 0;
            }
            out.prefix_sizes[out.prefix_count++] = size;
        }
    }

    // These buffers are reused across all waves, with no C++ heap allocation
    // on a normal 3x10 frame except optional parity traces.
    constexpr int slots = FrameResult::neighbor_wave;
    const int batch_slots = std::min(slots, in.budget);
    const int bs_slots = batch_slots * in.stations;
    HybridBuffer<double, slots * 64> bs_load(batch_slots * n), bs_queue(batch_slots * n),
        bs_time(batch_slots * n), bs_out(batch_slots * n), leo_load(batch_slots * n),
        leo_time(batch_slots * n), leo_out(batch_slots * n), bs_frequencies(batch_slots * n);
    HybridBuffer<double, slots * 16> bs_e(bs_slots), occupied(bs_slots), solver_old_left(bs_slots);
    HybridBuffer<CacheRow, FrameResult::max_budget * 16> cache(in.budget * in.stations);
    HybridBuffer<double, FrameResult::max_budget * 64> cache_freq(in.budget * n);
    HybridBuffer<CacheRow, slots * 16> unique_rows(bs_slots);
    HybridBuffer<int, slots * 16> unique_for_row(bs_slots), lookup_index(bs_slots);
    int cache_count = 0;
    auto wave = [&](int count, int parent, Move& last_move, bool& accepted_any) {
        const auto wave_start = Clock::now();
        const int begin = out.used;
        int pending = 0, unique_count = 0;
        out.bs_requested += count * in.stations;
        for (int row = 0; row < count; ++row) {
            const int candidate = begin + row;
            for (int station = 0; station < in.stations; ++station) {
                const int row_slot = row * in.stations + station;
                const CacheRow key{station, candidate};
                int node_slot = 0;
                while (node_slot < unique_count
                        && (unique_rows[node_slot].station != station
                            || !same_bs_key(in, out, unique_rows[node_slot], key))) {
                    ++node_slot;
                }
                unique_for_row[row_slot] = node_slot;
                if (node_slot < unique_count) {
                    ++out.bs_coalesced;
                    continue;
                }
                unique_rows[unique_count++] = key;
                int existing = cache_count - 1;
                while (existing >= 0 && !same_bs_key(in, out, cache[existing], key)) {
                    --existing;
                }
                if (existing >= 0) {
                    ++out.bs_hits;
                    lookup_index[node_slot] = -1 - existing;
                    continue;
                }
                ++out.bs_misses;
                lookup_index[node_slot] = pending;
                const auto* mask = out.mask(candidate);
                const int offset = station * in.users;
                for (int j = 0; j < in.users; ++j) {
                    const int u = offset + j, index = pending * in.users + j;
                    const bool to_bs = !in.local[u] && mask[u];
                    bs_load[index] = to_bs ? in.workload[u] : 0.0;
                    bs_time[index] = to_bs ? in.bs_time[u] : 0.0;
                    bs_queue[index] = in.queue_bs[u];
                }
                bs_e[pending] = in.debt[station];
                occupied[pending] = in.old_occupied[station];
                solver_old_left[pending++] = in.bs_solver_old_left[station];
            }
            for (int u = 0; u < n; ++u) {
                const bool to_sat = !in.local[u] && !out.mask(candidate)[u];
                const int index = row * n + u;
                const double upload = to_sat ? sat_upload[u] : 0.0;
                leo_load[index] = to_sat ? in.workload[u] : 0.0;
                const double available = (in.tau - upload) - in.propagation[u];
                // Python tolerates only tiny RF numerical slack, with the
                // input validator supplying the fixed route masks.
                if (to_sat && available < -1e-9) {
                    throw std::invalid_argument("selected satellite route exceeds the slot horizon");
                }
                leo_time[index] = std::max(0.0, available);
            }
        }

        if (pending > 0) {
            const auto t_bs = Clock::now();
            const bool bs_ok = solve_bs(in.users, pending, bs_load.data(), bs_queue.data(), bs_e.data(),
                                       bs_time.data(), occupied.data(), solver_old_left.data(), bs_out.data());
            out.bs_ms += elapsed_ms(t_bs);
            if (!bs_ok) {
                return FrameStatus::bs_fallback;
            }
        }
        const auto t_leo = Clock::now();
        const bool leo_ok = solve_leo(n, count, leo_load.data(), in.queue_sat, leo_time.data(), leo_out.data());
        out.leo_ms += elapsed_ms(t_leo);
        if (!leo_ok) {
            return FrameStatus::leo_fallback;
        }
        for (int row = 0; row < count * in.stations; ++row) {
            const int lookup = lookup_index[unique_for_row[row]];
            const double* frequency = lookup < 0 ? cache_freq.data() + (-1 - lookup) * in.users
                                                  : bs_out.data() + lookup * in.users;
            std::copy_n(frequency, in.users, bs_frequencies.data() + row * in.users);
        }
        if (in.cache_enabled) {
            for (int i = 0; i < unique_count; ++i) {
                const int lookup = lookup_index[i];
                if (lookup >= 0) {
                    cache[cache_count] = unique_rows[i];
                    std::copy_n(bs_out.data() + lookup * in.users, in.users, cache_freq.data() + cache_count * in.users);
                    ++cache_count;
                }
            }
        }

        for (int row = 0; row < count; ++row) {
            const int index = begin + row;
            TraceEntry& entry = out.path[index];
            const auto* bs = bs_frequencies.data() + row * n;
            const auto* sat = leo_out.data() + row * n;
            for (int u = 0; u < n; ++u) {
                if (!std::isfinite(bs[u]) || !std::isfinite(sat[u]) || bs[u] < 0.0 || sat[u] < 0.0) {
                    return FrameStatus::physical_error;
                }
            }
            bool physical_ok = true;
            entry.score = exact_score(in, out.mask(index), bs, sat, leo_time.data() + row * n, physical_ok);
            if (!physical_ok || !std::isfinite(entry.score)) {
                return FrameStatus::physical_error;
            }
            if (in.trace_allocations) {
                std::copy_n(bs, n, out.trace_bs_frequency.data() + index * n);
                std::copy_n(sat, n, out.trace_sat_frequency.data() + index * n);
            }
            entry.parent = parent;
            entry.optional_k = optional_cardinality(out, out.mask(index));
            if (parent < 0) {
                if (out.winner < 0 || entry.score < out.path[out.winner].score
                        || (entry.score == out.path[out.winner].score
                            && std::memcmp(out.mask(index), out.mask(out.winner), n) < 0)) {
                    copy_winner(out, index, bs, sat);
                }
                continue;
            }
            entry.incumbent = out.winner;
            entry.accepted = entry.score < out.path[out.winner].score;
            if (entry.accepted) {
                ++out.successful_moves;
                copy_winner(out, index, bs, sat);
                accepted_any = true;
                last_move = entry.move;
            }
        }

        out.batch_sizes[out.rounds] = count;
        out.batch_ms[out.rounds] = elapsed_ms(wave_start);
        out.batch_best[out.rounds++] = out.path[out.winner].score;
        out.used += count;
        return FrameStatus::ok;
    };

    Move last_move = Move::prefix;
    bool accepted_any = false;
    out.status = wave(out.prefix_count, -1, last_move, accepted_any);
    out.first = out.winner;
    bool swaps_first = false;
    while (out.status == FrameStatus::ok && out.used < in.budget) {
        const int parent = out.winner;
        const int count = neighbors(in, out, parent, swaps_first);
        if (count == 0) {
            break;
        }
        accepted_any = false;
        out.status = wave(count, parent, last_move, accepted_any);
        if (accepted_any) {
            swaps_first = last_move == Move::flip;
        }
    }
    out.total_ms = elapsed_ms(start);
    out.search_ms = std::max(0.0, out.total_ms - out.bs_ms - out.leo_ms);
    return out;
}

} // namespace lda
