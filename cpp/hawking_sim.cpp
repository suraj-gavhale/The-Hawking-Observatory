#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using Real = long double;
using Index = std::uint64_t;
using Engine = std::mt19937_64;

struct Model {
    std::array<Real, 2> q{0.35, 0.65};
    std::array<Real, 2> multiplier{1.0, 1.8};
    std::array<Real, 2> flip_rate{0.25, 0.40};
    std::optional<Index> channels;
};

struct Options {
    Model model;
    Index paths = 1;
    Index seed = 42;
    std::vector<Real> times{0, 1, 5};
    std::string method = "thinned";
    std::optional<std::string> event_file;
};

const char* usage =
    "Hawking Observatory | C++17 simulator\n"
    "Usage: hawking_sim [--paths N] [--times 0,1,5] [--seed S]\n"
    "                   [--q0 Q --q1 Q --m0 M --m1 M --alpha A --beta B]\n"
    "                   [--channels inf|K] [--method thinned|direct] [--events FILE]\n"
    "stdout CSV: path,t,energy,count,z. --events additionally writes all emissions.\n";

Index parse_index(const std::string& value, const std::string& name) {
    Index result = 0;
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::invalid_argument(name + " requires an unsigned integer");
    }
    return result;
}

Real parse_real(const std::string& value, const std::string& name) {
    std::size_t end = 0;
    double result;
    try {
        result = std::stod(value, &end);
    } catch (const std::exception&) {
        throw std::invalid_argument(name + " requires a finite number");
    }
    if (end != value.size() || !std::isfinite(result) || result < 0) {
        throw std::invalid_argument(name + " requires a finite nonnegative number");
    }
    return result;
}

std::vector<Real> parse_times(const std::string& value) {
    if (value.empty() || value.back() == ',') {
        throw std::invalid_argument("--times needs comma-separated observation times");
    }
    std::istringstream stream(value);
    std::vector<Real> times;
    std::string token;
    while (std::getline(stream, token, ',')) {
        const auto t = parse_real(token, "--times");
        if (!times.empty() && t <= times.back()) {
            throw std::invalid_argument("--times must be strictly increasing");
        }
        times.push_back(t);
    }
    return times;
}

Options parse_options(int argc, char** argv) {
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (i + 1 == argc) throw std::invalid_argument("missing value for " + key);
        const std::string val = argv[++i];
        if (key == "--paths") opt.paths = parse_index(val, key);
        else if (key == "--seed") opt.seed = parse_index(val, key);
        else if (key == "--times") opt.times = parse_times(val);
        else if (key == "--channels") {
            if (val == "inf") opt.model.channels.reset();
            else opt.model.channels = parse_index(val, key);
        }
        else if (key == "--method") opt.method = val;
        else if (key == "--events") opt.event_file = val;
        else if (key == "--q0" || key == "--q1")
            opt.model.q[key.back() - '0'] = parse_real(val, key);
        else if (key == "--m0" || key == "--m1")
            opt.model.multiplier[key.back() - '0'] = parse_real(val, key);
        else if (key == "--alpha" || key == "--beta")
            opt.model.flip_rate[key == "--beta"] = parse_real(val, key);
        else throw std::invalid_argument("unknown option " + key);
    }
    if (opt.paths == 0) throw std::invalid_argument("--paths must be positive");
    if (opt.model.channels && *opt.model.channels == 0)
        throw std::invalid_argument("finite --channels must be positive");
    if (opt.model.q[0] >= 1 || opt.model.q[1] >= 1)
        throw std::invalid_argument("q must lie in [0,1)");
    if (opt.method != "direct" && opt.method != "thinned")
        throw std::invalid_argument("--method must be direct or thinned");
    return opt;
}

Real uniform(Engine& rng) {
    return std::ldexp(static_cast<Real>(rng() >> 12) + 0.5L, -52);
}

Index mix_seed(Index input) {
    input += 0x9e3779b97f4a7c15ULL;
    input = (input ^ (input >> 30)) * 0xbf58476d1ce4e5b9ULL;
    input = (input ^ (input >> 27)) * 0x94d049bb133111ebULL;
    return input ^ (input >> 31);
}

struct ChannelLaw {
    Real log_q = 0;
    Real mass = 1;
    std::optional<Index> cap;

    ChannelLaw(Real q, std::optional<Index> limit) : cap(limit) {
        if (q > 0) {
            log_q = std::log(q);
            if (cap) mass = -std::expm1(static_cast<Real>(*cap) * log_q);
        }
    }

    Index draw(Engine& rng) const {
        if (log_q == 0 || (cap && *cap == 1)) return 0;
        const auto n = static_cast<Index>(std::floor(std::log1p(-uniform(rng) * mass) / log_q));

        return cap ? std::min(n, *cap - 1) : n;
    }
};

struct State {
    int z = 0;
    Real e = 1;
    Real t = 0;
    Index count = 0;
};

class Sampler {
    const Model& model;
    std::array<ChannelLaw, 2> channels;
    std::array<Real, 2> factors;
    std::array<Real, 2> bounds;
    std::ostream* events;

    void evolve_hidden(State& state, Real dt, Engine& rng) const {
        const auto total = model.flip_rate[0] + model.flip_rate[1];
        if (dt == 0 || model.flip_rate[state.z] == 0) return;
        const auto mix = -std::expm1(-total * dt);
        const auto switch_probability = (model.flip_rate[state.z] / total) * mix;
        if (uniform(rng) < switch_probability) state.z ^= 1;
    }

    void emit(Index path, State& state, Engine& rng) const {
        const auto n = channels[state.z].draw(rng);

        std::gamma_distribution<Real> g1(1.5L), g2(2.0L + static_cast<Real>(n));
        const auto x = g1(rng);
        const auto u = x / (x + g2(rng));
        const auto old_e = state.e;
        const auto old_z = state.z;
        state.e *= u;
        state.z ^= static_cast<int>(n % 2);
        ++state.count;
        if (events) {
            *events << path << ',' << state.t << ',' << n << ',' << old_e << ','
                    << state.e << ',' << old_e - state.e << ',' << old_z << ',' << state.z << '\n';
        }
    }

public:
    Sampler(const Model& params, std::ostream* event_stream) :
        model(params),
        channels{ChannelLaw(params.q[0], params.channels), ChannelLaw(params.q[1], params.channels)},
        factors{model.multiplier[0] * channels[0].mass, model.multiplier[1] * channels[1].mass},
        bounds{model.flip_rate[0] > 0 ? std::max(factors[0], factors[1]) : factors[0],
               model.flip_rate[1] > 0 ? std::max(factors[0], factors[1]) : factors[1]},
        events(event_stream) {}

    void advance(Index path, State& state, Real target, bool thin, Engine& rng) const {
        while (state.t < target) {
            const auto factor = state.e * state.e * std::sqrt(state.e);
            const auto emission_rate = factor * factors[state.z];
            const auto bound = bounds[state.z];
            const auto clock_rate = thin ? factor * bound : emission_rate + model.flip_rate[state.z];
            const auto remaining = target - state.t;
            const auto wait = clock_rate > 0 ? -std::log(uniform(rng)) / clock_rate :
                std::numeric_limits<Real>::infinity();
            if (wait > remaining) {
                if (thin) evolve_hidden(state, remaining, rng);
                state.t = target;
                break;
            }
            if (state.t + wait <= state.t) {
                throw std::runtime_error("event interval is below clock precision. Rescale the rates or times.");
            }
            state.t += wait;
            if (thin) {
                evolve_hidden(state, wait, rng);
                if (uniform(rng) < factors[state.z] / bound) emit(path, state, rng);
            } else if (uniform(rng) < emission_rate / clock_rate) {
                emit(path, state, rng);
            } else {
                state.z ^= 1;
            }
        }
    }
};

int run(const Options& opt) {
    std::ofstream events;
    if (opt.event_file) {
        events.exceptions(std::ios::failbit | std::ios::badbit);
        events.open(*opt.event_file);
        events << std::setprecision(17) << "path,t,channel,energy_before,energy_after,emitted,z_before,z_after\n";
    }
    std::cout.exceptions(std::ios::failbit | std::ios::badbit);
    std::cout << std::setprecision(17) << "path,t,energy,count,z\n";
    Sampler sampler(opt.model, opt.event_file ? &events : nullptr);
    for (Index path = 0; path < opt.paths; ++path) {
        Engine rng(mix_seed(opt.seed + path));
        State state;
        for (const auto t : opt.times) {
            sampler.advance(path, state, t, opt.method == "thinned", rng);
            std::cout << path << ',' << t << ',' << state.e << ',' << state.count << ',' << state.z << '\n';
        }
    }
    if (opt.event_file) events.close();
    std::cout.flush();
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    try {
        return run(parse_options(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "hawking_sim: " << e.what() << '\n';
        return 2;
    }
}
