#pragma once

#include "rabitq/linalg.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rabitq {

inline constexpr std::size_t kQueryBits = 4;
inline constexpr std::uint32_t kQueryMaxVal = (1u << kQueryBits) - 1u;
inline constexpr float kErrorEpsilon0 = 2.5f;

struct QuantizerConfig {
    std::size_t bits = 1;
    Metric metric = Metric::L2;
    RotationType rotation = RotationType::FWHT;
    std::uint64_t seed = 42;
};

struct PreparedQuery {
    std::size_t dim = 0;
    std::size_t padded_dim = 0;
    std::size_t words = 0;
    float norm = 0.0f;
    float norm_sq = 0.0f;
    float q_add = 0.0f;
    float q_sum = 0.0f;
    float q_bias = 0.0f;
    float q_pop = 0.0f;
    float q_dot = 0.0f;
    float q_vl = 0.0f;
    float q_delta = 0.0f;
    float c_bias = 0.0f;
    float c_pop = 0.0f;
    float c_plane = 0.0f;
    std::vector<float> rotated_unit;
    std::vector<float> rotated_res;
    std::vector<std::uint64_t> bit_planes;
    std::vector<std::uint8_t> q_u4;
    std::vector<std::uint8_t> fastscan_lut;

    const std::uint64_t* plane(std::size_t bit) const noexcept {
        return bit_planes.data() + bit * words;
    }
};

struct EncodedVectorResult {
    std::vector<std::uint64_t> sign_code;
    std::vector<std::uint64_t> ex_planes;
    std::vector<std::uint8_t> ex_u7_packed;
    float norm = 0.0f;
    float f_add = 0.0f;
    float f_rescale_1 = 0.0f;
    float f_error_1 = 0.0f;
    float f_rescale_ex = 0.0f;
    float f_error_ex = 0.0f;
    float alpha_1 = 0.0f;
    float alpha_ex = 0.0f;
    std::uint16_t pop_b = 0;
    std::uint32_t sum_c = 0;
};

class RaBitQuantizer {
public:
    RaBitQuantizer() = default;
    RaBitQuantizer(std::size_t dim, std::uint64_t seed,
                   std::size_t bits = 1,
                   Metric metric = Metric::L2,
                   RotationType rot_type = RotationType::FWHT);

    void fit(const float* data, std::size_t count);
    void fit_with_centroid(std::vector<float> centroid, RotationTransform rotation);
    void fit_with_centroid(std::vector<float> centroid, OrthogonalMatrix rotation);

    void encode_batch(const float* data, std::size_t count, std::size_t num_threads = 1);
    std::size_t encode_one(const float* vec);
    EncodedVectorResult encode_with_centroid(const float* vec, const float* centroid,
                                             const float* rotated_centroid = nullptr) const;
    void clear_codes() noexcept;

    PreparedQuery prepare_query(const float* query, std::uint64_t rng_seed = 0,
                                bool stochastic_rounding = true) const;
    PreparedQuery prepare_query_with_residual(const float* raw_query,
                                              const float* centroid,
                                              const float* rotated_query,
                                              const float* rotated_centroid,
                                              std::uint64_t rng_seed = 0,
                                              bool stochastic_rounding = true) const;

    float estimate_inner_product_float(std::size_t idx, const PreparedQuery& q) const noexcept;
    float estimate_inner_product_4bit(std::size_t idx, const PreparedQuery& q) const noexcept;
    float estimate_inner_product_bbit_float(std::size_t idx, const PreparedQuery& q) const noexcept;
    float estimate_inner_product_bbit_4bit(std::size_t idx, const PreparedQuery& q) const noexcept;

    float estimate_distance_stage1(std::size_t idx, const PreparedQuery& q,
                                   bool clamp_zero = true) const noexcept;
    float estimate_distance_stage1_unclamped(std::size_t idx, const PreparedQuery& q) const noexcept;
    float estimate_distance_stage2(std::size_t idx, const PreparedQuery& q,
                                   bool clamp_zero = true) const noexcept;
    float estimate_distance_2stage(std::size_t idx, const PreparedQuery& q,
                                   float kth_dist, bool clamp_zero = true) const noexcept;

    float estimate_l2_sq_float(std::size_t idx, const PreparedQuery& q,
                               bool clamp_zero = true) const noexcept;
    float estimate_l2_sq_4bit(std::size_t idx, const PreparedQuery& q,
                              bool clamp_zero = true) const noexcept;
    float estimate_l2_sq_bbit(std::size_t idx, const PreparedQuery& q,
                              bool clamp_zero = true) const noexcept;

    std::uint64_t bitwise_dot_4bit(std::size_t idx, const PreparedQuery& q) const noexcept;
    float eval_ex_dot_float(std::size_t idx, const float* q_rot) const noexcept;
    std::uint64_t eval_shifted_dot_4bit(std::size_t idx, const PreparedQuery& q,
                                        std::uint64_t sign_dot) const noexcept;

    float compute_stage1_from_dot(std::size_t idx, const PreparedQuery& q,
                                  std::uint32_t sign_dot) const noexcept;
    float compute_stage2_from_shifted_dot(std::size_t idx, const PreparedQuery& q,
                                          std::uint32_t shifted_dot) const noexcept;

    std::size_t dim() const noexcept { return dim_; }
    std::size_t padded_dim() const noexcept { return padded_dim_; }
    std::size_t words_per_vec() const noexcept { return words_; }
    std::size_t bits() const noexcept { return bits_; }
    Metric metric() const noexcept { return metric_; }
    RotationType rotation_type() const noexcept { return rotation_.type; }
    std::size_t count() const noexcept { return norms_.size(); }
    std::uint64_t seed() const noexcept { return seed_; }
    float inv_sqrt_d() const noexcept { return inv_sqrt_d_; }
    std::size_t ex_planes_per_vec() const noexcept { return (bits_ > 1 && bits_ < 8) ? (bits_ - 1) : 0; }
    std::size_t u7_bytes_per_vec() const noexcept { return (bits_ == 8) ? (((padded_dim_ + 7) / 8) * 7) : 0; }

    const std::vector<float>& centroid() const noexcept { return centroid_; }
    const RotationTransform& rotation() const noexcept { return rotation_; }
    const std::vector<std::uint64_t>& codes() const noexcept { return sign_codes_; }
    const std::vector<std::uint64_t>& ex_codes() const noexcept { return ex_codes_; }
    const std::vector<std::uint8_t>& ex_u7_codes() const noexcept { return ex_u7_codes_; }
    const std::vector<float>& norms() const noexcept { return norms_; }
    const std::vector<float>& o_bar_dot_o() const noexcept { return alpha_1_; }
    const std::vector<float>& alpha_ex() const noexcept { return alpha_ex_; }
    const std::vector<float>& f_add() const noexcept { return f_add_; }
    const std::vector<float>& f_rescale_1() const noexcept { return f_rescale_1_; }
    const std::vector<float>& f_error_1() const noexcept { return f_error_1_; }
    const std::vector<float>& f_rescale_ex() const noexcept { return f_rescale_ex_; }
    const std::vector<float>& f_error_ex() const noexcept { return f_error_ex_; }
    const std::vector<std::uint16_t>& pop_b() const noexcept { return pop_b_; }
    const std::vector<std::uint32_t>& sum_c() const noexcept { return sum_c_; }

    const std::uint64_t* code_ptr(std::size_t idx) const noexcept {
        return sign_codes_.data() + idx * words_;
    }
    const std::uint64_t* ex_plane_ptr(std::size_t idx, std::size_t plane) const noexcept {
        return ex_codes_.data() + (idx * (bits_ - 1) + plane) * words_;
    }
    const std::uint8_t* ex_u7_ptr(std::size_t idx) const noexcept {
        return ex_u7_codes_.data() + idx * u7_bytes_per_vec();
    }

    struct SerializedState {
        std::size_t dim = 0;
        std::size_t padded_dim = 0;
        std::size_t bits = 1;
        Metric metric = Metric::L2;
        std::uint64_t seed = 0;
        std::vector<float> centroid;
        RotationTransform rotation;
        std::vector<std::uint64_t> sign_codes;
        std::vector<std::uint64_t> ex_codes;
        std::vector<std::uint8_t> ex_u7_codes;
        std::vector<float> norms;
        std::vector<float> alpha_1;
        std::vector<float> alpha_ex;
        std::vector<float> f_add;
        std::vector<float> f_rescale_1;
        std::vector<float> f_error_1;
        std::vector<float> f_rescale_ex;
        std::vector<float> f_error_ex;
        std::vector<std::uint16_t> pop_b;
        std::vector<std::uint32_t> sum_c;
    };

    void set_encoded_state(SerializedState state);

    std::size_t code_bytes() const noexcept;
    std::size_t quantized_total_bytes() const noexcept;
    double compression_ratio_codes_only() const noexcept;
    double compression_ratio_total() const noexcept;

    static bool is_valid_bits(std::size_t bits) noexcept {
        return bits == 1 || bits == 2 || bits == 4 || bits == 8;
    }

    static std::size_t popcount_dot_u64(const std::uint64_t* bits,
                                        const std::uint64_t* planes,
                                        std::size_t words,
                                        std::size_t num_planes) noexcept;

    static std::size_t fastscan_bytes_per_plane(std::size_t padded_dim) noexcept {
        return ((padded_dim + 3) / 4) * 16;
    }

    static void build_nibble_lut(const std::uint8_t* q_u4, std::size_t padded_dim,
                                 std::uint8_t* lut_out) noexcept;
    static void pack_batch32_plane(const std::uint64_t* const* vec_ptrs,
                                   std::size_t valid_count,
                                   std::size_t padded_dim,
                                   std::uint8_t* out) noexcept;
    static void fastscan_batch32_scalar(const std::uint8_t* packed,
                                        const std::uint8_t* lut,
                                        std::size_t padded_dim,
                                        std::uint32_t* out32) noexcept;
    static void fastscan_batch32_avx2(const std::uint8_t* packed,
                                      const std::uint8_t* lut,
                                      std::size_t padded_dim,
                                      std::uint32_t* out32) noexcept;
    static void fastscan_batch32(const std::uint8_t* packed,
                                 const std::uint8_t* lut,
                                 std::size_t padded_dim,
                                 std::uint32_t* out32) noexcept;
    static void fastscan_batch32_bbit(const std::uint8_t* packed_planes,
                                      std::size_t num_planes,
                                      const std::uint8_t* lut,
                                      std::size_t padded_dim,
                                      std::uint32_t* out32) noexcept;
    static void fastscan_batch32_bbit_scalar(const std::uint8_t* packed_planes,
                                             std::size_t num_planes,
                                             const std::uint8_t* lut,
                                             std::size_t padded_dim,
                                             std::uint32_t* out32) noexcept;

    static void pack_u7(const std::uint8_t* vals, std::size_t padded_dim,
                        std::uint8_t* out) noexcept;
    static void unpack_u7(const std::uint8_t* packed, std::size_t padded_dim,
                          std::uint8_t* out) noexcept;

    static float compute_best_rescale(const float* abs_x, std::size_t padded_dim,
                                      std::size_t bits,
                                      std::vector<std::uint8_t>& mag_out);

private:
    std::size_t dim_ = 0;
    std::size_t padded_dim_ = 0;
    std::size_t words_ = 0;
    std::size_t bits_ = 1;
    Metric metric_ = Metric::L2;
    std::uint64_t seed_ = 0;
    float inv_sqrt_d_ = 0.0f;
    std::vector<float> centroid_;
    RotationTransform rotation_;

    std::vector<std::uint64_t> sign_codes_;
    std::vector<std::uint64_t> ex_codes_;
    std::vector<std::uint8_t> ex_u7_codes_;

    std::vector<float> norms_;
    std::vector<float> alpha_1_;
    std::vector<float> alpha_ex_;
    std::vector<float> f_add_;
    std::vector<float> f_rescale_1_;
    std::vector<float> f_error_1_;
    std::vector<float> f_rescale_ex_;
    std::vector<float> f_error_ex_;
    std::vector<std::uint16_t> pop_b_;
    std::vector<std::uint32_t> sum_c_;
};

}
