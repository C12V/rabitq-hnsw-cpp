#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rabitq {

enum class Metric : std::uint8_t {
    L2 = 0,
    InnerProduct = 1,
};

enum class RotationType : std::uint8_t {
    Householder = 0,
    FWHT = 1,
};

std::size_t next_power_of_two(std::size_t n) noexcept;

struct OrthogonalMatrix {
    std::size_t dim = 0;
    std::vector<float> pt_data;

    void apply_pt(const float* in, float* out) const noexcept;
    void apply_p(const float* in, float* out) const noexcept;
    float at_pt(std::size_t r, std::size_t c) const noexcept {
        return pt_data[r * dim + c];
    }
};

OrthogonalMatrix make_orthogonal_matrix(std::size_t dim, std::uint64_t seed);

struct FWHTRotation {
    static constexpr std::size_t kRounds = 3;

    std::size_t dim = 0;
    std::size_t padded_dim = 0;
    std::vector<std::uint8_t> signs;

    void apply_forward(const float* in, float* out) const noexcept;
    void apply_inverse(const float* in, float* out) const noexcept;
    void apply_forward_padded(const float* in, float* out) const noexcept;
    void apply_inverse_padded(const float* in, float* out) const noexcept;
};

FWHTRotation make_fwht_rotation(std::size_t dim, std::uint64_t seed);

struct RotationTransform {
    RotationType type = RotationType::FWHT;
    std::size_t in_dim = 0;
    std::size_t out_dim = 0;
    OrthogonalMatrix matrix;
    FWHTRotation fwht;

    void apply_forward(const float* in, float* out) const noexcept;
    void apply_inverse(const float* in, float* out) const noexcept;
    std::size_t storage_bytes() const noexcept;
    bool valid() const noexcept;
};

RotationTransform make_rotation(std::size_t dim, std::uint64_t seed,
                                RotationType type = RotationType::FWHT);

float dot_product(const float* a, const float* b, std::size_t dim) noexcept;
float l2_norm_sq(const float* a, std::size_t dim) noexcept;
float l2_norm(const float* a, std::size_t dim) noexcept;
float l2_distance_sq(const float* a, const float* b, std::size_t dim) noexcept;
float distance_by_metric(const float* a, const float* b, std::size_t dim, Metric metric) noexcept;

std::vector<float> compute_centroid(const float* data, std::size_t count, std::size_t dim);

struct KMeansResult {
    std::size_t k = 0;
    std::size_t dim = 0;
    std::vector<float> centroids;
    std::vector<std::uint32_t> assignments;
};

KMeansResult kmeans_pp(const float* data, std::size_t count, std::size_t dim,
                       std::size_t k, std::size_t max_iters, std::uint64_t seed);

}
