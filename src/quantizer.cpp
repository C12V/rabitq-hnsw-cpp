#include "rabitq/quantizer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace rabitq {

namespace {

inline constexpr float kNormEps = 1e-12f;

std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

double uniform01(std::uint64_t& state) noexcept {
    return static_cast<double>(splitmix64(state) >> 11) * (1.0 / 9007199254740992.0);
}

std::size_t words_for_dim(std::size_t dim) noexcept {
    return (dim + 63) / 64;
}

float compute_error_factor(float norm, double alpha, std::size_t padded_dim, Metric metric) noexcept {
    if (norm <= kNormEps || alpha <= static_cast<double>(kNormEps)) {
        return 0.0f;
    }
    const double clamped_alpha = std::min(alpha, 1.0);
    const double ortho_norm = std::sqrt(std::max(0.0, 1.0 - clamped_alpha * clamped_alpha));
    const double denom_dim = std::sqrt(static_cast<double>(std::max<std::size_t>(1, padded_dim - 1)));
    const double l2_err = 2.0 * static_cast<double>(norm) * (ortho_norm / clamped_alpha)
                        * (static_cast<double>(kErrorEpsilon0) / denom_dim);
    return static_cast<float>(metric == Metric::InnerProduct ? 0.5 * l2_err : l2_err);
}

std::uint64_t hash_query_seed(std::uint64_t base_seed, const float* rotated, std::size_t len) noexcept {
    std::uint64_t h = base_seed ^ 0x243f6a8885a308d3ULL;
    for (std::size_t i = 0; i < len; ++i) {
        const std::uint32_t bits = std::bit_cast<std::uint32_t>(rotated[i]);
        h ^= bits + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return (h == 0) ? 0x9e3779b97f4a7c15ULL : h;
}

}

RaBitQuantizer::RaBitQuantizer(std::size_t dim, std::uint64_t seed,
                               std::size_t bits, Metric metric, RotationType rot_type)
    : dim_(dim),
      bits_(bits),
      metric_(metric),
      seed_(seed) {
    if (dim == 0) {
        throw std::invalid_argument("dimension must be greater than zero");
    }
    if (!is_valid_bits(bits)) {
        throw std::invalid_argument("bits must be one of {1, 2, 4, 8}");
    }
    padded_dim_ = (rot_type == RotationType::FWHT || dim > 256) ? next_power_of_two(dim) : dim;
    if (padded_dim_ > 65535) {
        throw std::invalid_argument("padded dimension exceeds uint16_t popcount limit");
    }
    words_ = words_for_dim(padded_dim_);
    inv_sqrt_d_ = static_cast<float>(1.0 / std::sqrt(static_cast<double>(padded_dim_)));
    rotation_.type = (dim > 256) ? RotationType::FWHT : rot_type;
    rotation_.in_dim = dim;
    rotation_.out_dim = padded_dim_;
}

void RaBitQuantizer::fit(const float* data, std::size_t count) {
    centroid_ = compute_centroid(data, count, dim_);
    rotation_ = make_rotation(dim_, seed_, rotation_.type);
    padded_dim_ = rotation_.out_dim;
    words_ = words_for_dim(padded_dim_);
    inv_sqrt_d_ = static_cast<float>(1.0 / std::sqrt(static_cast<double>(padded_dim_)));
    clear_codes();
}

void RaBitQuantizer::fit_with_centroid(std::vector<float> centroid, RotationTransform rotation) {
    if (centroid.size() != dim_ || !rotation.valid() || rotation.in_dim != dim_) {
        throw std::invalid_argument("centroid or rotation dimension mismatch");
    }
    centroid_ = std::move(centroid);
    rotation_ = std::move(rotation);
    padded_dim_ = rotation_.out_dim;
    words_ = words_for_dim(padded_dim_);
    inv_sqrt_d_ = static_cast<float>(1.0 / std::sqrt(static_cast<double>(padded_dim_)));
    clear_codes();
}

void RaBitQuantizer::fit_with_centroid(std::vector<float> centroid, OrthogonalMatrix matrix) {
    RotationTransform rt;
    rt.type = RotationType::Householder;
    rt.in_dim = matrix.dim;
    rt.out_dim = matrix.dim;
    rt.matrix = std::move(matrix);
    fit_with_centroid(std::move(centroid), std::move(rt));
}

void RaBitQuantizer::clear_codes() noexcept {
    sign_codes_.clear();
    ex_codes_.clear();
    ex_u7_codes_.clear();
    norms_.clear();
    alpha_1_.clear();
    alpha_ex_.clear();
    f_add_.clear();
    f_rescale_1_.clear();
    f_error_1_.clear();
    f_rescale_ex_.clear();
    f_error_ex_.clear();
    pop_b_.clear();
    sum_c_.clear();
}

float RaBitQuantizer::compute_best_rescale(const float* abs_x, std::size_t padded_dim,
                                           std::size_t bits,
                                           std::vector<std::uint8_t>& mag_out) {
    mag_out.assign(padded_dim, 0u);
    if (bits <= 1 || padded_dim == 0) {
        return 1.0f;
    }

    const std::uint32_t max_mag = (1u << (bits - 1)) - 1u;

    if (bits <= 4) {
        struct Event {
            float t;
            std::uint32_t idx;
            std::uint8_t next_k;
        };
        std::vector<Event> events;
        events.reserve(padded_dim * max_mag);

        double ip_num = 0.0;
        for (std::size_t i = 0; i < padded_dim; ++i) {
            const float y = abs_x[i];
            ip_num += 0.5 * static_cast<double>(y);
            if (y > 1e-12f) {
                const double inv_y = 1.0 / static_cast<double>(y);
                for (std::uint32_t k = 1; k <= max_mag; ++k) {
                    events.push_back({static_cast<float>(static_cast<double>(k) * inv_y),
                                      static_cast<std::uint32_t>(i),
                                      static_cast<std::uint8_t>(k)});
                }
            }
        }
        std::sort(events.begin(), events.end(),
                  [](const Event& a, const Event& b) {
                      if (a.t != b.t) {
                          return a.t < b.t;
                      }
                      if (a.idx != b.idx) {
                          return a.idx < b.idx;
                      }
                      return a.next_k < b.next_k;
                  });

        double norm_sq = 0.25 * static_cast<double>(padded_dim);
        double best_cos = ip_num / std::sqrt(norm_sq);
        std::size_t best_end = 0;
        float best_t = 0.0f;

        std::size_t pos = 0;
        while (pos < events.size()) {
            const float cur_t = events[pos].t;
            std::size_t end = pos;
            while (end < events.size() && events[end].t == cur_t) {
                const Event& ev = events[end];
                ip_num += static_cast<double>(abs_x[ev.idx]);
                norm_sq += 2.0 * static_cast<double>(ev.next_k);
                ++end;
            }
            const double c = ip_num / std::sqrt(norm_sq);
            if (c > best_cos) {
                best_cos = c;
                best_end = end;
                best_t = (end < events.size()) ? (0.5f * (cur_t + events[end].t)) : (cur_t * 1.0001f);
            }
            pos = end;
        }

        for (std::size_t i = 0; i < best_end; ++i) {
            mag_out[events[i].idx] = events[i].next_k;
        }
        return best_t;
    }

    const double sqrt_d = std::sqrt(static_cast<double>(padded_dim));
    const double t_lo = 3.0 * sqrt_d;
    const double t_hi = 80.0 * sqrt_d;

    auto eval_t = [&](double t) -> double {
        double ip_num = 0.0;
        double norm_sq = 0.0;
        for (std::size_t i = 0; i < padded_dim; ++i) {
            const double y = static_cast<double>(abs_x[i]);
            const std::uint32_t e = std::min(max_mag, static_cast<std::uint32_t>(t * y));
            const double eh = static_cast<double>(e) + 0.5;
            ip_num += eh * y;
            norm_sq += eh * eh;
        }
        return ip_num / std::sqrt(norm_sq);
    };

    double best_t = t_lo;
    double best_cos = -1.0;
    const int coarse_steps = 48;
    const double log_lo = std::log(t_lo);
    const double log_hi = std::log(t_hi);
    for (int s = 0; s <= coarse_steps; ++s) {
        const double frac = static_cast<double>(s) / static_cast<double>(coarse_steps);
        const double t = std::exp(log_lo + frac * (log_hi - log_lo));
        const double c = eval_t(t);
        if (c > best_cos) {
            best_cos = c;
            best_t = t;
        }
    }

    const double fine_lo = std::max(1.0, best_t * 0.72);
    const double fine_hi = best_t * 1.38;
    const int fine_steps = 28;
    for (int s = 0; s <= fine_steps; ++s) {
        const double frac = static_cast<double>(s) / static_cast<double>(fine_steps);
        const double t = fine_lo + frac * (fine_hi - fine_lo);
        const double c = eval_t(t);
        if (c > best_cos) {
            best_cos = c;
            best_t = t;
        }
    }

    for (std::size_t i = 0; i < padded_dim; ++i) {
        const double y = static_cast<double>(abs_x[i]);
        const std::uint32_t e = std::min(max_mag, static_cast<std::uint32_t>(best_t * y));
        mag_out[i] = static_cast<std::uint8_t>(e);
    }
    return static_cast<float>(best_t);
}

void RaBitQuantizer::pack_u7(const std::uint8_t* vals, std::size_t padded_dim,
                             std::uint8_t* out) noexcept {
    const std::size_t groups = (padded_dim + 7) / 8;
    for (std::size_t g = 0; g < groups; ++g) {
        std::uint64_t acc = 0ULL;
        const std::size_t base = g * 8;
        for (std::size_t j = 0; j < 8; ++j) {
            const std::uint64_t v = (base + j < padded_dim) ? (vals[base + j] & 0x7Fu) : 0ULL;
            acc |= (v << (j * 7));
        }
        std::uint8_t* dst = out + g * 7;
        for (std::size_t b = 0; b < 7; ++b) {
            dst[b] = static_cast<std::uint8_t>((acc >> (b * 8)) & 0xFFu);
        }
    }
}

void RaBitQuantizer::unpack_u7(const std::uint8_t* packed, std::size_t padded_dim,
                               std::uint8_t* out) noexcept {
    const std::size_t groups = (padded_dim + 7) / 8;
    for (std::size_t g = 0; g < groups; ++g) {
        const std::uint8_t* src = packed + g * 7;
        std::uint64_t acc = 0ULL;
        for (std::size_t b = 0; b < 7; ++b) {
            acc |= (static_cast<std::uint64_t>(src[b]) << (b * 8));
        }
        const std::size_t base = g * 8;
        for (std::size_t j = 0; j < 8 && base + j < padded_dim; ++j) {
            out[base + j] = static_cast<std::uint8_t>((acc >> (j * 7)) & 0x7Fu);
        }
    }
}

EncodedVectorResult RaBitQuantizer::encode_with_centroid(const float* vec,
                                                         const float* centroid,
                                                         const float* rotated_centroid) const {
    if (!rotation_.valid()) {
        throw std::logic_error("quantizer must be fitted before encoding");
    }

    EncodedVectorResult out;
    out.sign_code.assign(words_, 0ULL);
    const std::size_t ex_p = ex_planes_per_vec();
    if (ex_p > 0) {
        out.ex_planes.assign(ex_p * words_, 0ULL);
    }
    if (bits_ == 8) {
        out.ex_u7_packed.assign(u7_bytes_per_vec(), 0u);
    }

    std::vector<float> centered(dim_);
    double norm_sq = 0.0;
    double vec_dot_c = 0.0;
    for (std::size_t i = 0; i < dim_; ++i) {
        const float d = vec[i] - centroid[i];
        centered[i] = d;
        norm_sq += static_cast<double>(d) * static_cast<double>(d);
        vec_dot_c += static_cast<double>(vec[i]) * static_cast<double>(centroid[i]);
    }

    const float norm = static_cast<float>(std::sqrt(norm_sq));
    out.norm = norm;
    out.f_add = (metric_ == Metric::InnerProduct)
              ? static_cast<float>(-vec_dot_c)
              : static_cast<float>(norm_sq);

    if (norm <= kNormEps) {
        return out;
    }

    std::vector<float> rotated(padded_dim_);
    if (rotated_centroid != nullptr) {
        rotation_.apply_forward(vec, rotated.data());
        const float inv_norm = 1.0f / norm;
        for (std::size_t i = 0; i < padded_dim_; ++i) {
            rotated[i] = (rotated[i] - rotated_centroid[i]) * inv_norm;
        }
    } else {
        const float inv_norm = 1.0f / norm;
        for (float& v : centered) {
            v *= inv_norm;
        }
        rotation_.apply_forward(centered.data(), rotated.data());
    }

    std::vector<float> abs_x(padded_dim_);
    double abs_sum = 0.0;
    std::uint16_t pop_b = 0;
    for (std::size_t i = 0; i < padded_dim_; ++i) {
        const bool positive = (rotated[i] >= 0.0f);
        if (positive) {
            out.sign_code[i >> 6] |= (1ULL << (i & 63));
            ++pop_b;
        }
        const float ax = std::abs(rotated[i]);
        abs_x[i] = ax;
        abs_sum += static_cast<double>(ax);
    }

    out.pop_b = pop_b;
    const double alpha_1 = abs_sum * static_cast<double>(inv_sqrt_d_);
    out.alpha_1 = static_cast<float>(alpha_1);
    const double sign_scale = (metric_ == Metric::InnerProduct) ? -static_cast<double>(norm)
                                                                : (-2.0 * static_cast<double>(norm));
    out.f_rescale_1 = (abs_sum > 1e-12) ? static_cast<float>(sign_scale / abs_sum) : 0.0f;
    out.f_error_1 = compute_error_factor(norm, alpha_1, padded_dim_, metric_);

    if (bits_ == 1) {
        out.alpha_ex = out.alpha_1;
        out.f_rescale_ex = out.f_rescale_1;
        out.f_error_ex = out.f_error_1;
        out.sum_c = pop_b;
        return out;
    }

    std::vector<std::uint8_t> mag;
    compute_best_rescale(abs_x.data(), padded_dim_, bits_, mag);

    const std::uint32_t half_level = 1u << (bits_ - 1);
    double ip_num_ex = 0.0;
    double norm_sq_ex = 0.0;
    std::uint32_t sum_c = 0;
    for (std::size_t i = 0; i < padded_dim_; ++i) {
        const bool positive = ((out.sign_code[i >> 6] >> (i & 63)) & 1ULL) != 0ULL;
        const std::uint32_t e = mag[i];
        const double eh = static_cast<double>(e) + 0.5;
        ip_num_ex += eh * static_cast<double>(abs_x[i]);
        norm_sq_ex += eh * eh;

        const std::uint32_t c = positive ? (half_level + e) : (half_level - 1u - e);
        sum_c += c;
        if (bits_ < 8) {
            const std::size_t w = i >> 6;
            const std::uint64_t mask = 1ULL << (i & 63);
            for (std::size_t p = 0; p < bits_ - 1; ++p) {
                if ((c >> p) & 1u) {
                    out.ex_planes[p * words_ + w] |= mask;
                }
            }
        }
    }

    if (bits_ == 8) {
        pack_u7(mag.data(), padded_dim_, out.ex_u7_packed.data());
    }

    const double alpha_ex = (norm_sq_ex > 1e-12) ? (ip_num_ex / std::sqrt(norm_sq_ex)) : 0.0;
    out.alpha_ex = static_cast<float>(alpha_ex);
    out.f_rescale_ex = (ip_num_ex > 1e-12) ? static_cast<float>(sign_scale / ip_num_ex) : 0.0f;
    out.f_error_ex = compute_error_factor(norm, alpha_ex, padded_dim_, metric_);
    out.sum_c = sum_c;
    return out;
}

std::size_t RaBitQuantizer::encode_one(const float* vec) {
    if (!rotation_.valid() || centroid_.size() != dim_) {
        throw std::logic_error("quantizer must be fitted before encoding");
    }
    EncodedVectorResult enc = encode_with_centroid(vec, centroid_.data());
    const std::size_t idx = norms_.size();
    sign_codes_.insert(sign_codes_.end(), enc.sign_code.begin(), enc.sign_code.end());
    if (bits_ > 1 && bits_ < 8) {
        ex_codes_.insert(ex_codes_.end(), enc.ex_planes.begin(), enc.ex_planes.end());
    } else if (bits_ == 8) {
        ex_u7_codes_.insert(ex_u7_codes_.end(), enc.ex_u7_packed.begin(), enc.ex_u7_packed.end());
    }
    norms_.push_back(enc.norm);
    alpha_1_.push_back(enc.alpha_1);
    alpha_ex_.push_back(enc.alpha_ex);
    f_add_.push_back(enc.f_add);
    f_rescale_1_.push_back(enc.f_rescale_1);
    f_error_1_.push_back(enc.f_error_1);
    pop_b_.push_back(enc.pop_b);
    if (bits_ > 1) {
        f_rescale_ex_.push_back(enc.f_rescale_ex);
        f_error_ex_.push_back(enc.f_error_ex);
        sum_c_.push_back(enc.sum_c);
    }
    return idx;
}

void RaBitQuantizer::encode_batch(const float* data, std::size_t count, std::size_t num_threads) {
    if (!rotation_.valid() || centroid_.size() != dim_) {
        throw std::logic_error("quantizer must be fitted before encoding");
    }
    if (count == 0) {
        return;
    }

    const std::size_t old_n = norms_.size();
    const std::size_t new_n = old_n + count;
    const std::size_t ex_p = ex_planes_per_vec();
    const std::size_t u7b = u7_bytes_per_vec();

    sign_codes_.resize(new_n * words_, 0ULL);
    if (ex_p > 0) {
        ex_codes_.resize(new_n * ex_p * words_, 0ULL);
    }
    if (u7b > 0) {
        ex_u7_codes_.resize(new_n * u7b, 0u);
    }
    norms_.resize(new_n, 0.0f);
    alpha_1_.resize(new_n, 0.0f);
    alpha_ex_.resize(new_n, 0.0f);
    f_add_.resize(new_n, 0.0f);
    f_rescale_1_.resize(new_n, 0.0f);
    f_error_1_.resize(new_n, 0.0f);
    pop_b_.resize(new_n, 0u);
    if (bits_ > 1) {
        f_rescale_ex_.resize(new_n, 0.0f);
        f_error_ex_.resize(new_n, 0.0f);
        sum_c_.resize(new_n, 0u);
    }

    auto worker = [&](std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            EncodedVectorResult enc = encode_with_centroid(data + i * dim_, centroid_.data());
            const std::size_t idx = old_n + i;
            std::memcpy(sign_codes_.data() + idx * words_, enc.sign_code.data(),
                        words_ * sizeof(std::uint64_t));
            if (ex_p > 0) {
                std::memcpy(ex_codes_.data() + idx * ex_p * words_, enc.ex_planes.data(),
                            ex_p * words_ * sizeof(std::uint64_t));
            }
            if (u7b > 0) {
                std::memcpy(ex_u7_codes_.data() + idx * u7b, enc.ex_u7_packed.data(), u7b);
            }
            norms_[idx] = enc.norm;
            alpha_1_[idx] = enc.alpha_1;
            alpha_ex_[idx] = enc.alpha_ex;
            f_add_[idx] = enc.f_add;
            f_rescale_1_[idx] = enc.f_rescale_1;
            f_error_1_[idx] = enc.f_error_1;
            pop_b_[idx] = enc.pop_b;
            if (bits_ > 1) {
                f_rescale_ex_[idx] = enc.f_rescale_ex;
                f_error_ex_[idx] = enc.f_error_ex;
                sum_c_[idx] = enc.sum_c;
            }
        }
    };

    const std::size_t threads = (num_threads == 0)
                                    ? std::max<std::size_t>(1, std::thread::hardware_concurrency())
                                    : num_threads;
    if (threads <= 1 || count < 256) {
        worker(0, count);
        return;
    }

    const std::size_t actual_threads = std::min(threads, count);
    const std::size_t chunk = (count + actual_threads - 1) / actual_threads;
    std::vector<std::jthread> pool;
    pool.reserve(actual_threads);
    for (std::size_t t = 0; t < actual_threads; ++t) {
        const std::size_t b = t * chunk;
        if (b >= count) {
            break;
        }
        const std::size_t e = std::min(count, b + chunk);
        pool.emplace_back(worker, b, e);
    }
}

PreparedQuery RaBitQuantizer::prepare_query_with_residual(const float* raw_query,
                                                          const float* centroid,
                                                          const float* rotated_query,
                                                          const float* rotated_centroid,
                                                          std::uint64_t rng_seed,
                                                          bool stochastic_rounding) const {
    PreparedQuery pq;
    pq.dim = dim_;
    pq.padded_dim = padded_dim_;
    pq.words = words_;
    pq.rotated_unit.assign(padded_dim_, 0.0f);
    pq.rotated_res.assign(padded_dim_, 0.0f);
    pq.bit_planes.assign(kQueryBits * words_, 0ULL);
    pq.q_u4.assign(padded_dim_, 0u);
    pq.fastscan_lut.assign(((padded_dim_ + 3) / 4) * 16, 0u);

    std::vector<float> centered(dim_);
    double norm_sq = 0.0;
    double q_dot_c = 0.0;
    for (std::size_t i = 0; i < dim_; ++i) {
        const float d = raw_query[i] - centroid[i];
        centered[i] = d;
        norm_sq += static_cast<double>(d) * static_cast<double>(d);
        q_dot_c += static_cast<double>(centroid[i]) * static_cast<double>(d);
    }

    pq.norm_sq = static_cast<float>(norm_sq);
    pq.norm = static_cast<float>(std::sqrt(norm_sq));
    pq.q_add = (metric_ == Metric::InnerProduct)
             ? static_cast<float>(-q_dot_c)
             : static_cast<float>(norm_sq);

    if (pq.norm <= kNormEps) {
        return pq;
    }

    if (rotated_query != nullptr && rotated_centroid != nullptr) {
        for (std::size_t i = 0; i < padded_dim_; ++i) {
            pq.rotated_res[i] = rotated_query[i] - rotated_centroid[i];
        }
    } else {
        rotation_.apply_forward(centered.data(), pq.rotated_res.data());
    }

    double q_sum = 0.0;
    const float inv_norm = 1.0f / pq.norm;
    for (std::size_t i = 0; i < padded_dim_; ++i) {
        q_sum += static_cast<double>(pq.rotated_res[i]);
        pq.rotated_unit[i] = pq.rotated_res[i] * inv_norm;
    }
    pq.q_sum = static_cast<float>(q_sum);

    float vl = pq.rotated_unit[0];
    float vu = pq.rotated_unit[0];
    for (std::size_t i = 1; i < padded_dim_; ++i) {
        vl = std::min(vl, pq.rotated_unit[i]);
        vu = std::max(vu, pq.rotated_unit[i]);
    }

    const double span = static_cast<double>(vu) - static_cast<double>(vl);
    const double delta = (span > 1e-12) ? (span / static_cast<double>(kQueryMaxVal)) : 0.0;
    std::uint64_t rng = (rng_seed == 0)
                            ? hash_query_seed(seed_, pq.rotated_unit.data(), padded_dim_)
                            : rng_seed;

    double sum_u = 0.0;
    for (std::size_t i = 0; i < padded_dim_; ++i) {
        std::uint32_t u = 0;
        if (delta > 0.0) {
            const double scaled = (static_cast<double>(pq.rotated_unit[i]) - static_cast<double>(vl)) / delta;
            const double lo = std::floor(scaled);
            double qv = lo;
            if (stochastic_rounding) {
                if (uniform01(rng) < (scaled - lo)) {
                    qv += 1.0;
                }
            } else {
                qv = std::round(scaled);
            }
            u = static_cast<std::uint32_t>(std::clamp(qv, 0.0, static_cast<double>(kQueryMaxVal)));
        }
        pq.q_u4[i] = static_cast<std::uint8_t>(u);
        sum_u += static_cast<double>(u);
        const std::size_t w = i >> 6;
        const std::uint64_t mask = 1ULL << (i & 63);
        for (std::size_t bit = 0; bit < kQueryBits; ++bit) {
            if ((u >> bit) & 1u) {
                pq.bit_planes[bit * words_ + w] |= mask;
            }
        }
    }

    build_nibble_lut(pq.q_u4.data(), padded_dim_, pq.fastscan_lut.data());

    const double d_p = static_cast<double>(padded_dim_);
    const double rq = static_cast<double>(pq.norm);
    const double base_bias = -static_cast<double>(vl) * d_p - delta * sum_u;
    const double inv_s = static_cast<double>(inv_sqrt_d_);

    pq.q_bias = static_cast<float>(rq * base_bias);
    pq.q_pop = static_cast<float>(rq * 2.0 * static_cast<double>(vl));
    pq.q_dot = static_cast<float>(rq * 2.0 * delta);
    pq.q_vl = static_cast<float>(rq * static_cast<double>(vl));
    pq.q_delta = static_cast<float>(rq * delta);

    pq.c_bias = static_cast<float>(inv_s * base_bias);
    pq.c_pop = static_cast<float>(inv_s * 2.0 * static_cast<double>(vl));
    pq.c_plane = static_cast<float>(inv_s * 2.0 * delta);
    return pq;
}

PreparedQuery RaBitQuantizer::prepare_query(const float* query, std::uint64_t rng_seed,
                                            bool stochastic_rounding) const {
    if (!rotation_.valid() || centroid_.size() != dim_) {
        throw std::logic_error("quantizer must be fitted before querying");
    }
    return prepare_query_with_residual(query, centroid_.data(), nullptr, nullptr,
                                       rng_seed, stochastic_rounding);
}

std::size_t RaBitQuantizer::popcount_dot_u64(const std::uint64_t* bits,
                                             const std::uint64_t* planes,
                                             std::size_t words,
                                             std::size_t num_planes) noexcept {
    std::size_t total = 0;
    for (std::size_t p = 0; p < num_planes; ++p) {
        const std::uint64_t* plane = planes + p * words;
        std::size_t acc = 0;
        for (std::size_t w = 0; w < words; ++w) {
            acc += static_cast<std::size_t>(std::popcount(bits[w] & plane[w]));
        }
        total += acc << p;
    }
    return total;
}

std::uint64_t RaBitQuantizer::bitwise_dot_4bit(std::size_t idx, const PreparedQuery& q) const noexcept {
    const std::uint64_t* bits = code_ptr(idx);
    const std::uint64_t* p0 = q.plane(0);
    const std::uint64_t* p1 = q.plane(1);
    const std::uint64_t* p2 = q.plane(2);
    const std::uint64_t* p3 = q.plane(3);
    std::uint64_t weighted = 0;
    for (std::size_t w = 0; w < words_; ++w) {
        const std::uint64_t bw = bits[w];
        weighted += static_cast<std::uint64_t>(std::popcount(bw & p0[w]))
                  + (static_cast<std::uint64_t>(std::popcount(bw & p1[w])) << 1)
                  + (static_cast<std::uint64_t>(std::popcount(bw & p2[w])) << 2)
                  + (static_cast<std::uint64_t>(std::popcount(bw & p3[w])) << 3);
    }
    return weighted;
}

std::uint64_t RaBitQuantizer::eval_shifted_dot_4bit(std::size_t idx, const PreparedQuery& q,
                                                    std::uint64_t sign_dot) const noexcept {
    if (bits_ == 1) {
        return sign_dot;
    }
    if (bits_ < 8) {
        std::uint64_t total = sign_dot << (bits_ - 1);
        for (std::size_t p = 0; p < bits_ - 1; ++p) {
            const std::uint64_t* bits = ex_plane_ptr(idx, p);
            const std::uint64_t* p0 = q.plane(0);
            const std::uint64_t* p1 = q.plane(1);
            const std::uint64_t* p2 = q.plane(2);
            const std::uint64_t* p3 = q.plane(3);
            std::uint64_t acc = 0;
            for (std::size_t w = 0; w < words_; ++w) {
                const std::uint64_t bw = bits[w];
                acc += static_cast<std::uint64_t>(std::popcount(bw & p0[w]))
                     + (static_cast<std::uint64_t>(std::popcount(bw & p1[w])) << 1)
                     + (static_cast<std::uint64_t>(std::popcount(bw & p2[w])) << 2)
                     + (static_cast<std::uint64_t>(std::popcount(bw & p3[w])) << 3);
            }
            total += acc << p;
        }
        return total;
    }
    const std::uint64_t* sbits = code_ptr(idx);
    const std::uint8_t* packed = ex_u7_ptr(idx);
    const std::size_t groups = (padded_dim_ + 7) / 8;
    std::uint64_t total = 0;
    for (std::size_t g = 0; g < groups; ++g) {
        const std::uint8_t* src = packed + g * 7;
        std::uint64_t acc = 0ULL;
        for (std::size_t b = 0; b < 7; ++b) {
            acc |= (static_cast<std::uint64_t>(src[b]) << (b * 8));
        }
        const std::size_t base = g * 8;
        for (std::size_t j = 0; j < 8 && base + j < padded_dim_; ++j) {
            const std::size_t i = base + j;
            const std::uint32_t e = static_cast<std::uint32_t>((acc >> (j * 7)) & 0x7Fu);
            const bool pos = ((sbits[i >> 6] >> (i & 63)) & 1ULL) != 0ULL;
            const std::uint32_t c = pos ? (128u + e) : (127u - e);
            total += static_cast<std::uint64_t>(c) * static_cast<std::uint64_t>(q.q_u4[i]);
        }
    }
    return total;
}

float RaBitQuantizer::eval_ex_dot_float(std::size_t idx, const float* q_rot) const noexcept {
    const std::uint64_t* sbits = code_ptr(idx);
    if (bits_ == 1) {
        double sum = 0.0;
        for (std::size_t i = 0; i < padded_dim_; ++i) {
            const bool pos = ((sbits[i >> 6] >> (i & 63)) & 1ULL) != 0ULL;
            sum += pos ? static_cast<double>(q_rot[i]) : -static_cast<double>(q_rot[i]);
        }
        return static_cast<float>(sum);
    }

    if (bits_ < 8) {
        const std::uint64_t* ep0 = ex_plane_ptr(idx, 0);
        double sum = 0.0;
        if (bits_ == 2) {
            for (std::size_t i = 0; i < padded_dim_; ++i) {
                const std::size_t w = i >> 6;
                const std::size_t b = i & 63;
                const std::uint32_t s = static_cast<std::uint32_t>((sbits[w] >> b) & 1ULL);
                const std::uint32_t l = static_cast<std::uint32_t>((ep0[w] >> b) & 1ULL);
                const float signed_mag = static_cast<float>(static_cast<int>((s << 1) | l)) - 1.5f;
                sum += static_cast<double>(signed_mag) * static_cast<double>(q_rot[i]);
            }
            return static_cast<float>(sum);
        }
        const std::uint64_t* ep1 = ex_plane_ptr(idx, 1);
        const std::uint64_t* ep2 = ex_plane_ptr(idx, 2);
        for (std::size_t i = 0; i < padded_dim_; ++i) {
            const std::size_t w = i >> 6;
            const std::size_t b = i & 63;
            const std::uint32_t c = static_cast<std::uint32_t>(
                ((ep0[w] >> b) & 1ULL)
                | (((ep1[w] >> b) & 1ULL) << 1)
                | (((ep2[w] >> b) & 1ULL) << 2)
                | (((sbits[w] >> b) & 1ULL) << 3));
            const float signed_mag = static_cast<float>(static_cast<int>(c)) - 7.5f;
            sum += static_cast<double>(signed_mag) * static_cast<double>(q_rot[i]);
        }
        return static_cast<float>(sum);
    }

    const std::uint8_t* packed = ex_u7_ptr(idx);
    const std::size_t groups = (padded_dim_ + 7) / 8;
    double sum = 0.0;
    for (std::size_t g = 0; g < groups; ++g) {
        const std::uint8_t* src = packed + g * 7;
        std::uint64_t acc = 0ULL;
        for (std::size_t b = 0; b < 7; ++b) {
            acc |= (static_cast<std::uint64_t>(src[b]) << (b * 8));
        }
        const std::size_t base = g * 8;
        for (std::size_t j = 0; j < 8 && base + j < padded_dim_; ++j) {
            const std::size_t i = base + j;
            const float eh = static_cast<float>((acc >> (j * 7)) & 0x7Fu) + 0.5f;
            const bool pos = ((sbits[i >> 6] >> (i & 63)) & 1ULL) != 0ULL;
            const float signed_mag = pos ? eh : -eh;
            sum += static_cast<double>(signed_mag) * static_cast<double>(q_rot[i]);
        }
    }
    return static_cast<float>(sum);
}

float RaBitQuantizer::compute_stage1_from_dot(std::size_t idx, const PreparedQuery& q,
                                              std::uint32_t sign_dot) const noexcept {
    const float ip_bar_q = q.q_bias + q.q_pop * static_cast<float>(pop_b_[idx])
                         + q.q_dot * static_cast<float>(sign_dot);
    return f_add_[idx] + q.q_add + f_rescale_1_[idx] * ip_bar_q;
}

float RaBitQuantizer::compute_stage2_from_shifted_dot(std::size_t idx, const PreparedQuery& q,
                                                      std::uint32_t shifted_dot) const noexcept {
    if (bits_ == 1) {
        return compute_stage1_from_dot(idx, q, shifted_dot);
    }
    const float h = static_cast<float>(1u << (bits_ - 1)) - 0.5f;
    const float ip_bar_q = q.q_vl * static_cast<float>(sum_c_[idx])
                         + q.q_delta * static_cast<float>(shifted_dot)
                         + h * q.q_bias;
    return f_add_[idx] + q.q_add + f_rescale_ex_[idx] * ip_bar_q;
}

float RaBitQuantizer::estimate_inner_product_float(std::size_t idx, const PreparedQuery& q) const noexcept {
    const float corr = alpha_1_[idx];
    if (corr <= kNormEps || q.norm <= kNormEps) {
        return 0.0f;
    }
    const std::uint64_t* bits = code_ptr(idx);
    double sum = 0.0;
    for (std::size_t i = 0; i < padded_dim_; ++i) {
        const bool b = ((bits[i >> 6] >> (i & 63)) & 1ULL) != 0ULL;
        const double qv = static_cast<double>(q.rotated_unit[i]);
        sum += b ? qv : -qv;
    }
    return static_cast<float>((sum * static_cast<double>(inv_sqrt_d_)) / static_cast<double>(corr));
}

float RaBitQuantizer::estimate_inner_product_4bit(std::size_t idx, const PreparedQuery& q) const noexcept {
    const float corr = alpha_1_[idx];
    if (corr <= kNormEps || q.norm <= kNormEps) {
        return 0.0f;
    }
    const std::uint64_t weighted = bitwise_dot_4bit(idx, q);
    const float o_bar_q = q.c_bias + q.c_pop * static_cast<float>(pop_b_[idx])
                        + q.c_plane * static_cast<float>(weighted);
    return o_bar_q / corr;
}

float RaBitQuantizer::estimate_inner_product_bbit_float(std::size_t idx, const PreparedQuery& q) const noexcept {
    if (bits_ == 1) {
        return estimate_inner_product_float(idx, q);
    }
    const float ro = norms_[idx];
    if (ro <= kNormEps || q.norm <= kNormEps) {
        return 0.0f;
    }
    const float dot_ex = eval_ex_dot_float(idx, q.rotated_unit.data());
    const float scale = (metric_ == Metric::InnerProduct)
                            ? (-f_rescale_ex_[idx] / ro)
                            : (-f_rescale_ex_[idx] / (2.0f * ro));
    return dot_ex * scale;
}

float RaBitQuantizer::estimate_inner_product_bbit_4bit(std::size_t idx, const PreparedQuery& q) const noexcept {
    if (bits_ == 1) {
        return estimate_inner_product_4bit(idx, q);
    }
    const float ro = norms_[idx];
    if (ro <= kNormEps || q.norm <= kNormEps) {
        return 0.0f;
    }
    const std::uint64_t sdot = bitwise_dot_4bit(idx, q);
    const std::uint64_t shdot = eval_shifted_dot_4bit(idx, q, sdot);
    const float h = static_cast<float>(1u << (bits_ - 1)) - 0.5f;
    const float ip_ex = q.q_vl * static_cast<float>(sum_c_[idx])
                      + q.q_delta * static_cast<float>(shdot)
                      + h * q.q_bias;
    const float scale = (metric_ == Metric::InnerProduct)
                            ? (-f_rescale_ex_[idx] / (ro * q.norm))
                            : (-f_rescale_ex_[idx] / (2.0f * ro * q.norm));
    return ip_ex * scale;
}

float RaBitQuantizer::estimate_distance_stage1_unclamped(std::size_t idx,
                                                           const PreparedQuery& q) const noexcept {
    if (norms_[idx] <= kNormEps) {
        return (metric_ == Metric::InnerProduct) ? (f_add_[idx] + q.q_add) : q.norm_sq;
    }
    if (q.norm <= kNormEps) {
        return f_add_[idx];
    }
    const std::uint32_t dot = static_cast<std::uint32_t>(bitwise_dot_4bit(idx, q));
    return compute_stage1_from_dot(idx, q, dot);
}

float RaBitQuantizer::estimate_distance_stage1(std::size_t idx, const PreparedQuery& q,
                                               bool clamp_zero) const noexcept {
    const float dist = estimate_distance_stage1_unclamped(idx, q);
    return (clamp_zero && metric_ == Metric::L2 && dist < 0.0f) ? 0.0f : dist;
}

float RaBitQuantizer::estimate_distance_stage2(std::size_t idx, const PreparedQuery& q,
                                               bool clamp_zero) const noexcept {
    if (norms_[idx] <= kNormEps) {
        return (metric_ == Metric::InnerProduct) ? (f_add_[idx] + q.q_add) : q.norm_sq;
    }
    if (q.norm <= kNormEps) {
        return f_add_[idx];
    }
    if (bits_ == 1) {
        const float dot = eval_ex_dot_float(idx, q.rotated_res.data());
        const float dist = f_add_[idx] + q.q_add + f_rescale_1_[idx] * dot;
        return (clamp_zero && metric_ == Metric::L2 && dist < 0.0f) ? 0.0f : dist;
    }
    const float dot_ex = eval_ex_dot_float(idx, q.rotated_res.data());
    const float dist = f_add_[idx] + q.q_add + f_rescale_ex_[idx] * dot_ex;
    return (clamp_zero && metric_ == Metric::L2 && dist < 0.0f) ? 0.0f : dist;
}

float RaBitQuantizer::estimate_distance_2stage(std::size_t idx, const PreparedQuery& q,
                                               float kth_dist, bool clamp_zero) const noexcept {
    const float est1 = estimate_distance_stage1_unclamped(idx, q);
    if (bits_ > 1 && (est1 - f_error_1_[idx] * q.norm) < kth_dist) {
        return estimate_distance_stage2(idx, q, clamp_zero);
    }
    return (clamp_zero && metric_ == Metric::L2 && est1 < 0.0f) ? 0.0f : est1;
}

float RaBitQuantizer::estimate_l2_sq_float(std::size_t idx, const PreparedQuery& q,
                                           bool clamp_zero) const noexcept {
    const float ro = norms_[idx];
    const float rq = q.norm;
    if (ro <= kNormEps) {
        return rq * rq;
    }
    if (rq <= kNormEps) {
        return ro * ro;
    }
    const float ip = estimate_inner_product_float(idx, q);
    const float dist = ro * ro + rq * rq - 2.0f * ro * rq * ip;
    return (clamp_zero && dist < 0.0f) ? 0.0f : dist;
}

float RaBitQuantizer::estimate_l2_sq_4bit(std::size_t idx, const PreparedQuery& q,
                                          bool clamp_zero) const noexcept {
    if (metric_ == Metric::L2) {
        return estimate_distance_stage1(idx, q, clamp_zero);
    }
    const float ro = norms_[idx];
    const float rq = q.norm;
    if (ro <= kNormEps) {
        return rq * rq;
    }
    if (rq <= kNormEps) {
        return ro * ro;
    }
    const float ip = estimate_inner_product_4bit(idx, q);
    const float dist = ro * ro + rq * rq - 2.0f * ro * rq * ip;
    return (clamp_zero && dist < 0.0f) ? 0.0f : dist;
}

float RaBitQuantizer::estimate_l2_sq_bbit(std::size_t idx, const PreparedQuery& q,
                                          bool clamp_zero) const noexcept {
    if (metric_ == Metric::L2) {
        return estimate_distance_stage2(idx, q, clamp_zero);
    }
    const float ro = norms_[idx];
    const float rq = q.norm;
    if (ro <= kNormEps) {
        return rq * rq;
    }
    if (rq <= kNormEps) {
        return ro * ro;
    }
    const float ip = estimate_inner_product_bbit_float(idx, q);
    const float dist = ro * ro + rq * rq - 2.0f * ro * rq * ip;
    return (clamp_zero && dist < 0.0f) ? 0.0f : dist;
}

void RaBitQuantizer::build_nibble_lut(const std::uint8_t* q_u4, std::size_t padded_dim,
                                      std::uint8_t* lut_out) noexcept {
    const std::size_t groups = (padded_dim + 3) / 4;
    for (std::size_t g = 0; g < groups; ++g) {
        const std::size_t base = g * 4;
        const std::uint8_t q0 = (base + 0 < padded_dim) ? q_u4[base + 0] : 0u;
        const std::uint8_t q1 = (base + 1 < padded_dim) ? q_u4[base + 1] : 0u;
        const std::uint8_t q2 = (base + 2 < padded_dim) ? q_u4[base + 2] : 0u;
        const std::uint8_t q3 = (base + 3 < padded_dim) ? q_u4[base + 3] : 0u;
        std::uint8_t* dst = lut_out + g * 16;
        for (std::uint8_t m = 0; m < 16; ++m) {
            std::uint8_t s = 0;
            if (m & 1u) s += q0;
            if (m & 2u) s += q1;
            if (m & 4u) s += q2;
            if (m & 8u) s += q3;
            dst[m] = s;
        }
    }
}

void RaBitQuantizer::pack_batch32_plane(const std::uint64_t* const* vec_ptrs,
                                        std::size_t valid_count,
                                        std::size_t padded_dim,
                                        std::uint8_t* out) noexcept {
    const std::size_t groups = (padded_dim + 3) / 4;
    std::memset(out, 0, groups * 16);
    const std::size_t n = std::min<std::size_t>(valid_count, 32);
    for (std::size_t g = 0; g < groups; ++g) {
        const std::size_t w = (g * 4) >> 6;
        const std::size_t shift = (g * 4) & 63;
        std::uint8_t* dst = out + g * 16;
        for (std::size_t v = 0; v < n; ++v) {
            const std::uint8_t nib = static_cast<std::uint8_t>((vec_ptrs[v][w] >> shift) & 0x0FULL);
            if (v < 16) {
                dst[v] |= nib;
            } else {
                dst[v - 16] |= static_cast<std::uint8_t>(nib << 4);
            }
        }
    }
}

void RaBitQuantizer::fastscan_batch32_scalar(const std::uint8_t* packed,
                                             const std::uint8_t* lut,
                                             std::size_t padded_dim,
                                             std::uint32_t* out32) noexcept {
    std::memset(out32, 0, 32 * sizeof(std::uint32_t));
    const std::size_t groups = (padded_dim + 3) / 4;
    for (std::size_t g = 0; g < groups; ++g) {
        const std::uint8_t* p = packed + g * 16;
        const std::uint8_t* l = lut + g * 16;
        for (std::size_t v = 0; v < 16; ++v) {
            const std::uint8_t byte = p[v];
            out32[v] += l[byte & 0x0Fu];
            out32[v + 16] += l[byte >> 4];
        }
    }
}

#ifdef __AVX2__
void RaBitQuantizer::fastscan_batch32_avx2(const std::uint8_t* packed,
                                           const std::uint8_t* lut,
                                           std::size_t padded_dim,
                                           std::uint32_t* out32) noexcept {
    std::memset(out32, 0, 32 * sizeof(std::uint32_t));
    const std::size_t groups = (padded_dim + 3) / 4;
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i mask00ff = _mm256_set1_epi16(0x00FF);

    auto flush_u16 = [&](__m256i lo_even, __m256i lo_odd, __m256i hi_even, __m256i hi_odd) {
        alignas(32) std::uint16_t buf_le[16], buf_lo[16], buf_he[16], buf_ho[16];
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf_le), lo_even);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf_lo), lo_odd);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf_he), hi_even);
        _mm256_store_si256(reinterpret_cast<__m256i*>(buf_ho), hi_odd);
        for (std::size_t i = 0; i < 8; ++i) {
            out32[2 * i] += static_cast<std::uint32_t>(buf_le[i]) + buf_le[i + 8];
            out32[2 * i + 1] += static_cast<std::uint32_t>(buf_lo[i]) + buf_lo[i + 8];
            out32[16 + 2 * i] += static_cast<std::uint32_t>(buf_he[i]) + buf_he[i + 8];
            out32[16 + 2 * i + 1] += static_cast<std::uint32_t>(buf_ho[i]) + buf_ho[i + 8];
        }
    };

    __m256i lo_even = _mm256_setzero_si256();
    __m256i lo_odd = _mm256_setzero_si256();
    __m256i hi_even = _mm256_setzero_si256();
    __m256i hi_odd = _mm256_setzero_si256();

    const std::size_t pairs = groups / 2;
    for (std::size_t p = 0; p < pairs; ++p) {
        const std::size_t off = p * 32;
        const __m256i codes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed + off));
        const __m256i lut_v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lut + off));

        const __m256i idx_lo = _mm256_and_si256(codes, mask0f);
        const __m256i idx_hi = _mm256_and_si256(_mm256_srli_epi16(codes, 4), mask0f);

        const __m256i v_lo = _mm256_shuffle_epi8(lut_v, idx_lo);
        const __m256i v_hi = _mm256_shuffle_epi8(lut_v, idx_hi);

        lo_even = _mm256_add_epi16(lo_even, _mm256_and_si256(v_lo, mask00ff));
        lo_odd = _mm256_add_epi16(lo_odd, _mm256_srli_epi16(v_lo, 8));
        hi_even = _mm256_add_epi16(hi_even, _mm256_and_si256(v_hi, mask00ff));
        hi_odd = _mm256_add_epi16(hi_odd, _mm256_srli_epi16(v_hi, 8));

        // Max per-lane value per pair is 60, so flushing every 512 pairs prevents uint16_t overflow.
        if (((p + 1) & 511u) == 0u) {
            flush_u16(lo_even, lo_odd, hi_even, hi_odd);
            lo_even = _mm256_setzero_si256();
            lo_odd = _mm256_setzero_si256();
            hi_even = _mm256_setzero_si256();
            hi_odd = _mm256_setzero_si256();
        }
    }

    flush_u16(lo_even, lo_odd, hi_even, hi_odd);

    if (groups & 1u) {
        const std::size_t g = groups - 1;
        const std::uint8_t* p = packed + g * 16;
        const std::uint8_t* l = lut + g * 16;
        for (std::size_t v = 0; v < 16; ++v) {
            const std::uint8_t byte = p[v];
            out32[v] += l[byte & 0x0Fu];
            out32[v + 16] += l[byte >> 4];
        }
    }
}
#else
void RaBitQuantizer::fastscan_batch32_avx2(const std::uint8_t* packed,
                                           const std::uint8_t* lut,
                                           std::size_t padded_dim,
                                           std::uint32_t* out32) noexcept {
    fastscan_batch32_scalar(packed, lut, padded_dim, out32);
}
#endif

void RaBitQuantizer::fastscan_batch32(const std::uint8_t* packed,
                                      const std::uint8_t* lut,
                                      std::size_t padded_dim,
                                      std::uint32_t* out32) noexcept {
#ifdef __AVX2__
    fastscan_batch32_avx2(packed, lut, padded_dim, out32);
#else
    fastscan_batch32_scalar(packed, lut, padded_dim, out32);
#endif
}

void RaBitQuantizer::fastscan_batch32_bbit(const std::uint8_t* packed_planes,
                                           std::size_t num_planes,
                                           const std::uint8_t* lut,
                                           std::size_t padded_dim,
                                           std::uint32_t* out32) noexcept {
    std::memset(out32, 0, 32 * sizeof(std::uint32_t));
    const std::size_t stride = fastscan_bytes_per_plane(padded_dim);
    std::uint32_t tmp[32];
    for (std::size_t p = 0; p < num_planes; ++p) {
        fastscan_batch32(packed_planes + p * stride, lut, padded_dim, tmp);
        for (std::size_t i = 0; i < 32; ++i) {
            out32[i] += tmp[i] << p;
        }
    }
}

void RaBitQuantizer::fastscan_batch32_bbit_scalar(const std::uint8_t* packed_planes,
                                                  std::size_t num_planes,
                                                  const std::uint8_t* lut,
                                                  std::size_t padded_dim,
                                                  std::uint32_t* out32) noexcept {
    std::memset(out32, 0, 32 * sizeof(std::uint32_t));
    const std::size_t stride = fastscan_bytes_per_plane(padded_dim);
    std::uint32_t tmp[32];
    for (std::size_t p = 0; p < num_planes; ++p) {
        fastscan_batch32_scalar(packed_planes + p * stride, lut, padded_dim, tmp);
        for (std::size_t i = 0; i < 32; ++i) {
            out32[i] += tmp[i] << p;
        }
    }
}

void RaBitQuantizer::set_encoded_state(SerializedState state) {
    if (state.dim == 0 || !is_valid_bits(state.bits) || !state.rotation.valid()) {
        throw std::invalid_argument("invalid quantizer state");
    }
    const std::size_t w = words_for_dim(state.padded_dim);
    const std::size_t n = state.norms.size();
    const std::size_t ex_p = (state.bits > 1 && state.bits < 8) ? (state.bits - 1) : 0;
    const std::size_t u7b = (state.bits == 8) ? (((state.padded_dim + 7) / 8) * 7) : 0;

    if (state.centroid.size() != state.dim ||
        state.rotation.in_dim != state.dim ||
        state.rotation.out_dim != state.padded_dim ||
        state.sign_codes.size() != n * w ||
        state.ex_codes.size() != n * ex_p * w ||
        state.ex_u7_codes.size() != n * u7b ||
        state.alpha_1.size() != n ||
        state.alpha_ex.size() != n ||
        state.f_add.size() != n ||
        state.f_rescale_1.size() != n ||
        state.f_error_1.size() != n ||
        state.pop_b.size() != n) {
        throw std::invalid_argument("inconsistent encoded quantizer state");
    }
    if (state.bits > 1 && (state.f_rescale_ex.size() != n ||
                           state.f_error_ex.size() != n ||
                           state.sum_c.size() != n)) {
        throw std::invalid_argument("inconsistent extended factor sizes");
    }

    dim_ = state.dim;
    padded_dim_ = state.padded_dim;
    words_ = w;
    bits_ = state.bits;
    metric_ = state.metric;
    seed_ = state.seed;
    inv_sqrt_d_ = static_cast<float>(1.0 / std::sqrt(static_cast<double>(padded_dim_)));
    centroid_ = std::move(state.centroid);
    rotation_ = std::move(state.rotation);
    sign_codes_ = std::move(state.sign_codes);
    ex_codes_ = std::move(state.ex_codes);
    ex_u7_codes_ = std::move(state.ex_u7_codes);
    norms_ = std::move(state.norms);
    alpha_1_ = std::move(state.alpha_1);
    alpha_ex_ = std::move(state.alpha_ex);
    f_add_ = std::move(state.f_add);
    f_rescale_1_ = std::move(state.f_rescale_1);
    f_error_1_ = std::move(state.f_error_1);
    f_rescale_ex_ = std::move(state.f_rescale_ex);
    f_error_ex_ = std::move(state.f_error_ex);
    pop_b_ = std::move(state.pop_b);
    sum_c_ = std::move(state.sum_c);
}

std::size_t RaBitQuantizer::code_bytes() const noexcept {
    return sign_codes_.size() * sizeof(std::uint64_t)
         + ex_codes_.size() * sizeof(std::uint64_t)
         + ex_u7_codes_.size() * sizeof(std::uint8_t);
}

std::size_t RaBitQuantizer::quantized_total_bytes() const noexcept {
    const std::size_t n = norms_.size();
    std::size_t meta = n * (3 * sizeof(float) + sizeof(std::uint16_t));
    if (bits_ > 1) {
        meta += n * (sizeof(float) + sizeof(float));
    }
    return code_bytes() + meta;
}

double RaBitQuantizer::compression_ratio_codes_only() const noexcept {
    const std::size_t cb = code_bytes();
    if (cb == 0 || dim_ == 0 || norms_.empty()) {
        return 0.0;
    }
    const double fp32_bytes = static_cast<double>(norms_.size()) * static_cast<double>(dim_) * sizeof(float);
    return fp32_bytes / static_cast<double>(cb);
}

double RaBitQuantizer::compression_ratio_total() const noexcept {
    const std::size_t tb = quantized_total_bytes();
    if (tb == 0 || dim_ == 0 || norms_.empty()) {
        return 0.0;
    }
    const double fp32_bytes = static_cast<double>(norms_.size()) * static_cast<double>(dim_) * sizeof(float);
    return fp32_bytes / static_cast<double>(tb);
}

}
