#include "rabitq/quantizer.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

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

}

RaBitQuantizer::RaBitQuantizer(std::size_t dim, std::uint64_t seed)
    : dim_(dim),
      words_(words_for_dim(dim)),
      seed_(seed),
      inv_sqrt_d_(dim > 0 ? static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim))) : 0.0f) {
    if (dim == 0) {
        throw std::invalid_argument("dimension must be greater than zero");
    }
}

void RaBitQuantizer::fit(const float* data, std::size_t count) {
    centroid_ = compute_centroid(data, count, dim_);
    rotation_ = make_orthogonal_matrix(dim_, seed_);
    clear_codes();
}

void RaBitQuantizer::fit_with_centroid(std::vector<float> centroid, OrthogonalMatrix rotation) {
    if (centroid.size() != dim_ || rotation.dim != dim_) {
        throw std::invalid_argument("centroid or rotation dimension mismatch");
    }
    centroid_ = std::move(centroid);
    rotation_ = std::move(rotation);
    clear_codes();
}

void RaBitQuantizer::clear_codes() noexcept {
    codes_.clear();
    norms_.clear();
    o_bar_dot_o_.clear();
}

void RaBitQuantizer::encode_batch(const float* data, std::size_t count) {
    codes_.reserve(codes_.size() + count * words_);
    norms_.reserve(norms_.size() + count);
    o_bar_dot_o_.reserve(o_bar_dot_o_.size() + count);
    for (std::size_t i = 0; i < count; ++i) {
        encode_one(data + i * dim_);
    }
}

std::size_t RaBitQuantizer::encode_one(const float* vec) {
    if (rotation_.dim != dim_ || centroid_.size() != dim_) {
        throw std::logic_error("quantizer must be fitted before encoding");
    }

    std::vector<float> centered(dim_);
    double norm_sq = 0.0;
    for (std::size_t i = 0; i < dim_; ++i) {
        const float d = vec[i] - centroid_[i];
        centered[i] = d;
        norm_sq += static_cast<double>(d) * static_cast<double>(d);
    }

    const std::size_t idx = norms_.size();
    const std::size_t base = codes_.size();
    codes_.resize(base + words_, 0ULL);

    const float norm = static_cast<float>(std::sqrt(norm_sq));
    if (norm <= kNormEps) {
        norms_.push_back(0.0f);
        o_bar_dot_o_.push_back(0.0f);
        return idx;
    }

    const float inv_norm = 1.0f / norm;
    for (float& v : centered) {
        v *= inv_norm;
    }

    std::vector<float> rotated(dim_);
    rotation_.apply_pt(centered.data(), rotated.data());

    // Since sign(x_i) aligns with x_i, (2*b_i - 1)*x_i reduces identically to |x_i|.
    double abs_sum = 0.0;
    for (std::size_t i = 0; i < dim_; ++i) {
        if (rotated[i] >= 0.0f) {
            codes_[base + (i >> 6)] |= (1ULL << (i & 63));
        }
        abs_sum += std::abs(static_cast<double>(rotated[i]));
    }

    norms_.push_back(norm);
    o_bar_dot_o_.push_back(static_cast<float>(abs_sum * static_cast<double>(inv_sqrt_d_)));
    return idx;
}

PreparedQuery RaBitQuantizer::prepare_query(const float* query, std::uint64_t rng_seed,
                                            bool stochastic_rounding) const {
    if (rotation_.dim != dim_ || centroid_.size() != dim_) {
        throw std::logic_error("quantizer must be fitted before querying");
    }

    PreparedQuery pq;
    pq.dim = dim_;
    pq.words = words_;
    pq.rotated.assign(dim_, 0.0f);
    pq.bit_planes.assign(kQueryBits * words_, 0ULL);

    std::vector<float> centered(dim_);
    double norm_sq = 0.0;
    for (std::size_t i = 0; i < dim_; ++i) {
        const float d = query[i] - centroid_[i];
        centered[i] = d;
        norm_sq += static_cast<double>(d) * static_cast<double>(d);
    }

    pq.norm_sq = static_cast<float>(norm_sq);
    pq.norm = static_cast<float>(std::sqrt(norm_sq));
    if (pq.norm <= kNormEps) {
        return pq;
    }

    const float inv_norm = 1.0f / pq.norm;
    for (float& v : centered) {
        v *= inv_norm;
    }

    rotation_.apply_pt(centered.data(), pq.rotated.data());

    float vl = pq.rotated[0];
    float vu = pq.rotated[0];
    for (std::size_t i = 1; i < dim_; ++i) {
        vl = std::min(vl, pq.rotated[i]);
        vu = std::max(vu, pq.rotated[i]);
    }

    const double span = static_cast<double>(vu) - static_cast<double>(vl);
    const double delta = (span > 1e-12) ? (span / static_cast<double>(kQueryMaxVal)) : 0.0;

    std::uint64_t rng = rng_seed;
    if (rng == 0) {
        std::uint64_t h = seed_ ^ 0x243f6a8885a308d3ULL;
        for (std::size_t i = 0; i < dim_; ++i) {
            h ^= std::bit_cast<std::uint32_t>(pq.rotated[i]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        rng = h;
    }

    double sum_u = 0.0;
    for (std::size_t i = 0; i < dim_; ++i) {
        std::uint32_t u = 0;
        if (delta > 0.0) {
            const double scaled = (static_cast<double>(pq.rotated[i]) - static_cast<double>(vl)) / delta;
            const double lo = std::floor(scaled);
            double qv = lo;
            if (stochastic_rounding) {
                const double frac = scaled - lo;
                if (uniform01(rng) < frac) {
                    qv += 1.0;
                }
            } else {
                qv = std::round(scaled);
            }
            u = static_cast<std::uint32_t>(std::clamp(qv, 0.0, static_cast<double>(kQueryMaxVal)));
        }
        sum_u += static_cast<double>(u);
        const std::size_t w = i >> 6;
        const std::uint64_t mask = 1ULL << (i & 63);
        for (std::size_t bit = 0; bit < kQueryBits; ++bit) {
            if ((u >> bit) & 1u) {
                pq.bit_planes[bit * words_ + w] |= mask;
            }
        }
    }

    const double inv_s = static_cast<double>(inv_sqrt_d_);
    pq.c_bias = static_cast<float>(inv_s * (-static_cast<double>(vl) * static_cast<double>(dim_) - delta * sum_u));
    pq.c_pop = static_cast<float>(inv_s * (2.0 * static_cast<double>(vl)));
    pq.c_plane = static_cast<float>(inv_s * (2.0 * delta));
    return pq;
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
    return static_cast<std::uint64_t>(
        popcount_dot_u64(code_ptr(idx), q.bit_planes.data(), words_, kQueryBits));
}

float RaBitQuantizer::estimate_inner_product_float(std::size_t idx, const PreparedQuery& q) const noexcept {
    const float corr = o_bar_dot_o_[idx];
    if (corr <= kNormEps || q.norm <= kNormEps) {
        return 0.0f;
    }
    const std::uint64_t* bits = code_ptr(idx);
    double sum = 0.0;
    for (std::size_t i = 0; i < dim_; ++i) {
        const std::uint64_t b = (bits[i >> 6] >> (i & 63)) & 1ULL;
        const double qv = static_cast<double>(q.rotated[i]);
        sum += b ? qv : -qv;
    }
    const double o_bar_q = sum * static_cast<double>(inv_sqrt_d_);
    return static_cast<float>(o_bar_q / static_cast<double>(corr));
}

float RaBitQuantizer::estimate_inner_product_4bit(std::size_t idx, const PreparedQuery& q) const noexcept {
    const float corr = o_bar_dot_o_[idx];
    if (corr <= kNormEps || q.norm <= kNormEps) {
        return 0.0f;
    }
    const std::uint64_t* bits = code_ptr(idx);
    std::size_t pop_b = 0;
    std::size_t weighted = 0;
    const std::uint64_t* p0 = q.plane(0);
    const std::uint64_t* p1 = q.plane(1);
    const std::uint64_t* p2 = q.plane(2);
    const std::uint64_t* p3 = q.plane(3);
    for (std::size_t w = 0; w < words_; ++w) {
        const std::uint64_t bw = bits[w];
        pop_b += static_cast<std::size_t>(std::popcount(bw));
        weighted += static_cast<std::size_t>(std::popcount(bw & p0[w]))
                  + (static_cast<std::size_t>(std::popcount(bw & p1[w])) << 1)
                  + (static_cast<std::size_t>(std::popcount(bw & p2[w])) << 2)
                  + (static_cast<std::size_t>(std::popcount(bw & p3[w])) << 3);
    }
    const float o_bar_q = q.c_bias + q.c_pop * static_cast<float>(pop_b)
                        + q.c_plane * static_cast<float>(weighted);
    return o_bar_q / corr;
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

void RaBitQuantizer::set_encoded_state(std::size_t dim, std::uint64_t seed,
                                       std::vector<float> centroid, OrthogonalMatrix rotation,
                                       std::vector<std::uint64_t> codes, std::vector<float> norms,
                                       std::vector<float> o_bar_dot_o) {
    if (dim == 0) {
        throw std::invalid_argument("dimension must be greater than zero");
    }
    const std::size_t w = words_for_dim(dim);
    if (centroid.size() != dim || rotation.dim != dim ||
        norms.size() != o_bar_dot_o.size() || codes.size() != norms.size() * w) {
        throw std::invalid_argument("inconsistent encoded quantizer state");
    }
    dim_ = dim;
    words_ = w;
    seed_ = seed;
    inv_sqrt_d_ = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)));
    centroid_ = std::move(centroid);
    rotation_ = std::move(rotation);
    codes_ = std::move(codes);
    norms_ = std::move(norms);
    o_bar_dot_o_ = std::move(o_bar_dot_o);
}

double RaBitQuantizer::compression_ratio_codes_only() const noexcept {
    if (codes_.empty() || dim_ == 0 || norms_.empty()) {
        return 0.0;
    }
    const double fp32_bytes = static_cast<double>(norms_.size()) * static_cast<double>(dim_) * sizeof(float);
    return fp32_bytes / static_cast<double>(code_bytes());
}

}
