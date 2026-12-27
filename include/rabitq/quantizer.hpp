#pragma once

#include "rabitq/linalg.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rabitq {

inline constexpr std::size_t kQueryBits = 4;
inline constexpr std::uint32_t kQueryMaxVal = (1u << kQueryBits) - 1u;

struct PreparedQuery {
    std::size_t dim = 0;
    std::size_t words = 0;
    float norm = 0.0f;
    float norm_sq = 0.0f;
    float c_bias = 0.0f;
    float c_pop = 0.0f;
    float c_plane = 0.0f;
    std::vector<float> rotated;
    std::vector<std::uint64_t> bit_planes;

    const std::uint64_t* plane(std::size_t bit) const noexcept {
        return bit_planes.data() + bit * words;
    }
};

class RaBitQuantizer {
public:
    RaBitQuantizer() = default;
    RaBitQuantizer(std::size_t dim, std::uint64_t seed);

    void fit(const float* data, std::size_t count);
    void fit_with_centroid(std::vector<float> centroid, OrthogonalMatrix rotation);

    void encode_batch(const float* data, std::size_t count);
    std::size_t encode_one(const float* vec);
    void clear_codes() noexcept;

    PreparedQuery prepare_query(const float* query, std::uint64_t rng_seed = 0,
                                bool stochastic_rounding = true) const;

    float estimate_inner_product_float(std::size_t idx, const PreparedQuery& q) const noexcept;
    float estimate_inner_product_4bit(std::size_t idx, const PreparedQuery& q) const noexcept;
    float estimate_l2_sq_float(std::size_t idx, const PreparedQuery& q,
                               bool clamp_zero = true) const noexcept;
    float estimate_l2_sq_4bit(std::size_t idx, const PreparedQuery& q,
                              bool clamp_zero = true) const noexcept;

    std::uint64_t bitwise_dot_4bit(std::size_t idx, const PreparedQuery& q) const noexcept;

    std::size_t dim() const noexcept { return dim_; }
    std::size_t words_per_vec() const noexcept { return words_; }
    std::size_t count() const noexcept { return norms_.size(); }
    std::uint64_t seed() const noexcept { return seed_; }
    float inv_sqrt_d() const noexcept { return inv_sqrt_d_; }

    const std::vector<float>& centroid() const noexcept { return centroid_; }
    const OrthogonalMatrix& rotation() const noexcept { return rotation_; }
    const std::vector<std::uint64_t>& codes() const noexcept { return codes_; }
    const std::vector<float>& norms() const noexcept { return norms_; }
    const std::vector<float>& o_bar_dot_o() const noexcept { return o_bar_dot_o_; }
    const std::uint64_t* code_ptr(std::size_t idx) const noexcept {
        return codes_.data() + idx * words_;
    }

    void set_encoded_state(std::size_t dim, std::uint64_t seed,
                           std::vector<float> centroid, OrthogonalMatrix rotation,
                           std::vector<std::uint64_t> codes, std::vector<float> norms,
                           std::vector<float> o_bar_dot_o);

    std::size_t code_bytes() const noexcept {
        return codes_.size() * sizeof(std::uint64_t);
    }
    std::size_t quantized_total_bytes() const noexcept {
        return code_bytes() + (norms_.size() + o_bar_dot_o_.size()) * sizeof(float);
    }
    double compression_ratio_codes_only() const noexcept;

    static std::size_t popcount_dot_u64(const std::uint64_t* bits,
                                        const std::uint64_t* planes,
                                        std::size_t words,
                                        std::size_t num_planes) noexcept;

private:
    std::size_t dim_ = 0;
    std::size_t words_ = 0;
    std::uint64_t seed_ = 0;
    float inv_sqrt_d_ = 0.0f;
    std::vector<float> centroid_;
    OrthogonalMatrix rotation_;
    std::vector<std::uint64_t> codes_;
    std::vector<float> norms_;
    std::vector<float> o_bar_dot_o_;
};

}
