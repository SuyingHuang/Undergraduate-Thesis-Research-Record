#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "coupled_kkt.hpp"
#include "legacy_seed.hpp"
#include "hybrid_search_core.hpp"

namespace py = pybind11;
namespace {

template<class T>
using InputArray = py::array_t<T, py::array::c_style | py::array::forcecast>;
using F64 = InputArray<double>;
using Bits = InputArray<std::uint8_t>;
using I64 = InputArray<std::int64_t>;

struct Engine {
    int stations, users;
    double f_ue, e_bs, q_ref;
    lda::SeedConfig bs, leo;
    int enum_limit, neighbor_budget;
};

Engine engine_from_dict(const py::dict& cfg) {
    const auto d = [&](const char* key) { return cfg[key].cast<double>(); };
    const auto i = [&](const char* key) { return cfg[key].cast<int>(); };
    Engine e{};
    e.stations = i("I"); e.users = i("J");
    e.f_ue = d("f_max_UE"); e.e_bs = d("E_max_BS"); e.q_ref = d("Q_ref_phys");
    const double phi = d("phi"), tau = d("tau"), w = d("w");
    const double qw = d("queue_weight"), pw = d("paoi_weight"), ew = d("energy_weight");
    const int iterations = i("newton_iter");
    e.bs = {d("f_max_BS"), d("kappa1"), phi, tau, w, qw, pw, ew, -1.,
            d("f_max_BS"), iterations};
    e.leo = {d("f_max_Sat"), d("kappa2"), phi, tau, w, qw, pw, 0., d("E_max_Sat"),
             d("sat_future_frequency"), iterations};
    e.enum_limit = i("completion_enum_limit");
    e.neighbor_budget = i("completion_neighbor_budget");
    if (e.stations <= 0 || e.users <= 0 || e.bs.capacity <= 0 || e.leo.capacity <= 0
        || e.bs.phi <= 0 || e.bs.tau <= 0 || e.q_ref <= 0 || e.e_bs <= 0)
        throw std::invalid_argument("invalid engine dimensions or physical constants");
    return e;
}

template<class T>
const T* sized(const InputArray<T>& a, int size, const char* label) {
    if (a.size() != size)
        throw std::invalid_argument(std::string(label) + " has the wrong length");
    return a.data();
}

template<class T>
py::array_t<T> vector_array(const T* values, int n) {
    py::array_t<T> out(n);
    std::copy_n(values, n, out.mutable_data());
    return out;
}

template<class T>
py::array_t<T> matrix_array(const T* values, int rows, int width) {
    py::array_t<T> out({rows, width});
    std::copy_n(values, rows * width, out.mutable_data());
    return out;
}

lda::NodeConfig node_config(const lda::SeedConfig& seed, const Engine& e,
                            double energy_weight, double old_left) {
    return {seed.capacity, seed.kappa, seed.phi, seed.tau, seed.w, seed.queue_weight,
            seed.paoi_weight, energy_weight, seed.energy_limit, seed.future_frequency,
            old_left, e.enum_limit, e.neighbor_budget};
}

// These callbacks are used only if the native recovery reports a binding
// nonlinear satellite branch. In the ordinary frame there is no Python work
// between the release and reacquisition of the GIL at the binding boundary.
bool recover(int n, const double* load, const double* queue, const double* time,
             const double* seed, const lda::NodeConfig& cfg, bool bs, double* out,
             const py::object& fallback, int& count) {
    if (lda::recover_primal(n, load, queue, time, seed, cfg, out))
        return true;
    py::gil_scoped_acquire acquire;
    if (fallback.is_none())
        return false;
    auto result = fallback(bs, vector_array(load, n), vector_array(queue, n),
                           vector_array(time, n), vector_array(seed, n),
                           cfg.energy_weight, cfg.old_left).cast<F64>();
    std::copy_n(sized(result, n, "nonlinear fallback"), n, out);
    ++count;
    return true;
}

bool bs_batch(const Engine& e, int n, int rows, const double* load, const double* queue,
              const double* debt, const double* transfer, const double* occupied,
              const double* old_left, double* result, const py::object& fallback, int& count) {
    lda::SmallBuffer<double, 1024> seed(n * rows);
    lda::SmallBuffer<double> duals(rows), time(n);
    if (!lda::legacy_bs_seed_batch(n, rows, load, queue, debt, transfer, occupied,
                                   e.bs, seed.data(), duals.data()))
        return false;
    if (e.bs.paoi_weight == 0.) {
        std::copy_n(seed.data(), n * rows, result);
        return true;
    }
    for (int row = 0; row < rows; ++row) {
        const auto stride = row * n;
        const auto cfg = node_config(e.bs, e, std::max(0., debt[row] * e.bs.energy_weight),
                                     std::max(0., old_left[row]));
        for (int j = 0; j < n; ++j)
            time[j] = e.bs.tau - std::max(transfer[stride + j], occupied[row]);
        if (!recover(n, load + stride, queue + stride, time.data(), seed.data() + stride,
                     cfg, true, result + stride, fallback, count))
            return false;
    }
    return true;
}

bool leo_batch(const Engine& e, int n, int rows, const double* load, const double* queue,
               const double* time, double* result, const py::object& fallback, int& count) {
    lda::SmallBuffer<double, 1024> seed(n * rows);
    if (!lda::legacy_leo_seed_batch(n, rows, load, queue, time, e.leo, seed.data()))
        return false;
    const auto cfg = node_config(e.leo, e, 0., 0.);
    for (int row = 0; row < rows; ++row) {
        const auto stride = row * n;
        if (!recover(n, load + stride, queue, time + stride, seed.data() + stride,
                     cfg, false, result + stride, fallback, count))
            return false;
    }
    return true;
}

py::dict bs_binding(const Engine& e, const F64& load, const F64& queue, const F64& debt,
                    const F64& transfer, const F64& occupied, const F64& old_left,
                    const py::object& fallback) {
    if (load.ndim() != 2 || load.shape(1) != e.users)
        throw std::invalid_argument("load must be a candidate-station by user matrix");
    const int n = e.users, rows = load.shape(0);
    const auto q = sized(queue, n * rows, "BS queue");
    const auto z = sized(debt, rows, "BS debt");
    const auto tx = sized(transfer, n * rows, "BS transmission");
    const auto prev = sized(occupied, rows, "BS old occupied time");
    const auto old = sized(old_left, rows, "BS old residual");
    py::array_t<double> frequencies({rows, n});
    bool ok = true;
    int count = 0;
    if (rows) {
        py::gil_scoped_release release;
        ok = bs_batch(e, n, rows, load.data(), q, z, tx, prev, old,
                      frequencies.mutable_data(), fallback, count);
    }

    py::dict out;
    out["status"] = ok ? 0 : 1;
    out["frequencies"] = ok ? py::object(frequencies) : py::none();
    out["solver_fallbacks"] = count;
    return out;
}

py::dict leo_binding(const Engine& e, const F64& load, const F64& queue, const F64& time,
                     const py::object& fallback) {
    if (load.ndim() != 2 || load.shape(1) != e.stations * e.users)
        throw std::invalid_argument("load must be a candidate by task matrix");
    const int n = load.shape(1), rows = load.shape(0);
    const auto q = sized(queue, n, "LEO queue");
    const auto t = sized(time, n * rows, "LEO available time");
    py::array_t<double> frequencies({rows, n});
    bool ok = true;
    int count = 0;
    if (rows) {
        py::gil_scoped_release release;
        ok = leo_batch(e, n, rows, load.data(), q, t, frequencies.mutable_data(), fallback, count);
    }

    py::dict out;
    out["status"] = ok ? 0 : 1;
    out["frequencies"] = ok ? py::object(frequencies) : py::none();
    out["solver_fallbacks"] = count;
    return out;
}

py::dict frame_binding(const Engine& e, std::int64_t frame, double forecast, int budget,
                       const F64& workload, const F64& logits, const F64& qb, const F64& qs,
                       const F64& debt, const F64& transfer_bs, const F64& sat_rate, const F64& prop,
                       const F64& old_occupied, const F64& old_bs_processed,
                       const F64& old_bs_residual, const F64& old_bs_energy,
                       const F64& old_sat_processed, const F64& bs_solver_old_left,
                       const I64& commitments, const Bits& local, const py::object& bs_allowed,
                       const py::object& sat_allowed, bool cache_enabled, bool trace_allocations,
                       const py::object& fallback) {
    const int stations = e.stations, users = e.users, n = stations * users;
    if (budget < 1 || budget > 16)
        throw std::invalid_argument("budget must be in [1, 16]");
    auto bs_ok = bs_allowed.is_none() ? Bits() : bs_allowed.cast<Bits>();
    auto sat_ok = sat_allowed.is_none() ? Bits() : sat_allowed.cast<Bits>();
    lda::FrameInput in{};
    in.stations = stations; in.users = users; in.frame = frame; in.budget = budget;
    in.forecast = forecast; in.phi = e.bs.phi; in.tau = e.bs.tau; in.w = e.bs.w;
    in.f_ue = e.f_ue; in.f_bs = e.bs.capacity; in.f_sat = e.leo.capacity;
    in.kappa_bs = e.bs.kappa; in.kappa_sat = e.leo.kappa;
    in.e_bs = e.e_bs; in.e_sat = e.leo.energy_limit; in.q_ref = e.q_ref;
    in.queue_weight = e.bs.queue_weight; in.paoi_weight = e.bs.paoi_weight;
    in.energy_weight = e.bs.energy_weight; in.sat_future_frequency = e.leo.future_frequency;
    in.workload = sized(workload, n, "workload"); in.logits = sized(logits, n, "logits");
    in.queue_bs = sized(qb, n, "BS queue"); in.queue_sat = sized(qs, n, "LEO queue");
    in.debt = sized(debt, stations, "BS debt"); in.bs_time = sized(transfer_bs, n, "BS transmission");
    in.sat_rate = sized(sat_rate, n, "LEO rate"); in.propagation = sized(prop, n, "LEO propagation");
    in.old_occupied = sized(old_occupied, stations, "BS old occupied time");
    in.old_bs_processed = sized(old_bs_processed, n, "BS old service");
    in.old_bs_residual = sized(old_bs_residual, n, "BS old residual");
    in.old_bs_energy = sized(old_bs_energy, stations, "BS old energy");
    in.old_sat_processed = sized(old_sat_processed, n, "LEO old service");
    in.bs_solver_old_left = sized(bs_solver_old_left, stations, "BS lower old residual");
    in.commitments = sized(commitments, stations, "LEO commitments");
    in.local = sized(local, n, "local routing");
    in.bs_ok = bs_allowed.is_none() ? nullptr : sized(bs_ok, n, "BS route eligibility");
    in.sat_ok = sat_allowed.is_none() ? nullptr : sized(sat_ok, n, "LEO route eligibility");
    in.cache_enabled = cache_enabled; in.trace_allocations = trace_allocations;
    int fallbacks = 0;
    const auto bs = [&](int width, int rows, const double* load, const double* queue,
                        const double* z, const double* tx, const double* occupied,
                        const double* old_left, double* f) {
        return bs_batch(e, width, rows, load, queue, z, tx, occupied, old_left, f, fallback, fallbacks);
    };
    const auto leo = [&](int width, int rows, const double* load, const double* queue,
                         const double* time, double* f) {
        return leo_batch(e, width, rows, load, queue, time, f, fallback, fallbacks);
    };
    const auto result = [&]() {
        py::gil_scoped_release release;
        return lda::select_action_hybrid_cpp(in, bs, leo);
    }();

    py::dict out;
    out["status"] = static_cast<int>(result.status);
    out["solver_fallbacks"] = fallbacks;
    if (result.status != lda::FrameStatus::ok)
        return out;
    const auto mask = [&](int index) {
        return matrix_array(result.masks.data() + index * n, stations, users);
    };
    out["b"] = mask(result.winner);
    out["f_bs"] = matrix_array(result.bs_frequency.data(), stations, users);
    out["f_sat"] = matrix_array(result.sat_frequency.data(), stations, users);
    out["score"] = result.path[result.winner].score;
    out["first"] = result.first;
    out["winner"] = result.winner;
    out["available"] = result.available;
    out["mandatory"] = result.mandatory;
    out["forecast_optional_k"] = result.forecast_optional_k;
    out["eligible"] = matrix_array(result.eligible.data(), stations, users);
    out["forced"] = matrix_array(result.forced.data(), stations, users);
    out["rank"] = vector_array(result.ranking.data(), result.available);
    out["pressure"] = vector_array(result.pressure.data(), n);
    out["station_order"] = vector_array(result.station_order.data(), stations);
    out["batches"] = vector_array(result.batch_sizes.data(), result.rounds);
    out["batch_ms"] = vector_array(result.batch_ms.data(), result.rounds);
    out["batch_best"] = vector_array(result.batch_best.data(), result.rounds);
    out["prefixes"] = vector_array(result.prefix_sizes.data(), result.prefix_count);
    out["bs_ms"] = result.bs_ms; out["leo_ms"] = result.leo_ms;
    out["search_ms"] = result.search_ms; out["total_ms"] = result.total_ms;
    out["cache_hits"] = result.bs_hits; out["cache_misses"] = result.bs_misses;
    out["cache_requested"] = result.bs_requested; out["cache_coalesced"] = result.bs_coalesced;
    py::list adds, drops;
    for (int station = 0; station < stations; ++station) {
        adds.append(vector_array(result.add_order.data() + station * users,
                                 result.station_optional_counts[station]));
        drops.append(vector_array(result.drop_order.data() + station * users,
                                  result.station_optional_counts[station]));
    }
    out["add_order"] = std::move(adds);
    out["drop_order"] = std::move(drops);
    // The primitive ledger avoids constructing one Python list per mask here.
    // The Python adapter materializes it only when feeding the accepted player.
    out["masks"] = matrix_array(result.masks.data(), result.used, n);
    py::array_t<double> scores(result.used);
    py::array_t<int> trace({result.used, 5});
    for (int k = 0; k < result.used; ++k) {
        const auto& step = result.path[k];
        scores.mutable_data()[k] = step.score;
        trace.mutable_data()[5 * k] = static_cast<int>(step.move);
        trace.mutable_data()[5 * k + 1] = step.parent;
        trace.mutable_data()[5 * k + 2] = step.incumbent;
        trace.mutable_data()[5 * k + 3] = step.optional_k;
        trace.mutable_data()[5 * k + 4] = int(step.accepted);
    }
    out["scores"] = std::move(scores);
    out["trace"] = std::move(trace);
    if (trace_allocations) {
        out["trace_bs_frequency"] = matrix_array(result.trace_bs_frequency.data(), result.used, n);
        out["trace_sat_frequency"] = matrix_array(result.trace_sat_frequency.data(), result.used, n);
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_lda_fast_cpp, m) {
    m.doc() = "Optional Path B C++17 coupled resources and hybrid search";
    auto numpy = py::module_::import("numpy._core._multiarray_umath");
    const auto features = numpy.attr("__cpu_features__").cast<py::dict>();
    const bool avx512 = features.contains("X86_V4") && features["X86_V4"].cast<bool>();
    const auto mapped_numpy = numpy.attr("__file__").cast<std::string>();
    lda::numerics::load_numpy_arithmetic(mapped_numpy.c_str(), avx512);
    py::class_<Engine>(m, "Engine")
        .def(py::init(&engine_from_dict));
    m.def("solve_bs_coupled_batch", &bs_binding,
          py::arg("engine"), py::arg("load"), py::arg("queue"), py::arg("debt"),
          py::arg("transfer"), py::arg("occupied"), py::arg("old_left"),
          py::arg("nonlinear_fallback") = py::none());
    m.def("solve_leo_coupled_batch", &leo_binding,
          py::arg("engine"), py::arg("load"), py::arg("queue"), py::arg("time"),
          py::arg("nonlinear_fallback") = py::none());
    m.def("select_action_hybrid_cpp", &frame_binding,
          py::arg("engine"), py::arg("frame"), py::arg("forecast"), py::arg("budget"),
          py::arg("workload"), py::arg("logits"), py::arg("q_bs"), py::arg("q_sat"),
          py::arg("debt"), py::arg("bs_time"), py::arg("sat_rate"), py::arg("propagation"),
          py::arg("old_occupied"), py::arg("old_bs_processed"), py::arg("old_bs_residual"),
          py::arg("old_bs_energy"), py::arg("old_sat_processed"), py::arg("bs_solver_old_left"),
          py::arg("commitments"), py::arg("local"), py::arg("bs_ok") = py::none(),
          py::arg("sat_ok") = py::none(), py::arg("cache_enabled") = true,
          py::arg("trace_allocations") = false, py::arg("nonlinear_fallback") = py::none());
}
