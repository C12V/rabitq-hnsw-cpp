#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rabitq {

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

float dot_product(const float* a, const float* b, std::size_t dim) noexcept;
float l2_norm_sq(const float* a, std::size_t dim) noexcept;
float l2_norm(const float* a, std::size_t dim) noexcept;
float l2_distance_sq(const float* a, const float* b, std::size_t dim) noexcept;

std::vector<float> compute_centroid(const float* data, std::size_t count, std::size_t dim);

}
