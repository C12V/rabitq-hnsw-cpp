#include "rabitq/linalg.hpp"

#include <cmath>
#include <random>
#include <stdexcept>

namespace rabitq {

void OrthogonalMatrix::apply_pt(const float* in, float* out) const noexcept {
    const std::size_t n = dim;
    for (std::size_t r = 0; r < n; ++r) {
        const float* row = pt_data.data() + r * n;
        float acc = 0.0f;
        for (std::size_t c = 0; c < n; ++c) {
            acc += row[c] * in[c];
        }
        out[r] = acc;
    }
}

void OrthogonalMatrix::apply_p(const float* in, float* out) const noexcept {
    const std::size_t n = dim;
    for (std::size_t c = 0; c < n; ++c) {
        out[c] = 0.0f;
    }
    for (std::size_t r = 0; r < n; ++r) {
        const float* row = pt_data.data() + r * n;
        const float x = in[r];
        for (std::size_t c = 0; c < n; ++c) {
            out[c] += row[c] * x;
        }
    }
}

OrthogonalMatrix make_orthogonal_matrix(std::size_t dim, std::uint64_t seed) {
    if (dim == 0) {
        throw std::invalid_argument("dimension must be greater than zero");
    }

    std::mt19937_64 rng(seed);
    std::normal_distribution<double> dist(0.0, 1.0);

    std::vector<double> a(dim * dim);
    for (double& v : a) {
        v = dist(rng);
    }

    std::vector<double> q(dim * dim, 0.0);
    for (std::size_t i = 0; i < dim; ++i) {
        q[i * dim + i] = 1.0;
    }

    std::vector<double> v(dim);
    for (std::size_t k = 0; k < dim; ++k) {
        const std::size_t len = dim - k;
        double norm_sq = 0.0;
        for (std::size_t i = 0; i < len; ++i) {
            const double val = a[(k + i) * dim + k];
            v[i] = val;
            norm_sq += val * val;
        }

        if (norm_sq < 1e-30) {
            continue;
        }

        const double norm = std::sqrt(norm_sq);
        v[0] += (v[0] >= 0.0) ? norm : -norm;

        double vtv = 0.0;
        for (std::size_t i = 0; i < len; ++i) {
            vtv += v[i] * v[i];
        }
        if (vtv < 1e-30) {
            continue;
        }
        const double beta = 2.0 / vtv;

        for (std::size_t c = k; c < dim; ++c) {
            double dot = 0.0;
            for (std::size_t i = 0; i < len; ++i) {
                dot += v[i] * a[(k + i) * dim + c];
            }
            const double scale = beta * dot;
            for (std::size_t i = 0; i < len; ++i) {
                a[(k + i) * dim + c] -= scale * v[i];
            }
        }

        for (std::size_t r = 0; r < dim; ++r) {
            double dot = 0.0;
            for (std::size_t i = 0; i < len; ++i) {
                dot += q[r * dim + (k + i)] * v[i];
            }
            const double scale = beta * dot;
            for (std::size_t i = 0; i < len; ++i) {
                q[r * dim + (k + i)] -= scale * v[i];
            }
        }
    }

    // Mezzadri sign fix keeps Q Haar-distributed over O(D).
    for (std::size_t k = 0; k < dim; ++k) {
        if (a[k * dim + k] < 0.0) {
            for (std::size_t r = 0; r < dim; ++r) {
                q[r * dim + k] = -q[r * dim + k];
            }
        }
    }

    OrthogonalMatrix mat;
    mat.dim = dim;
    mat.pt_data.resize(dim * dim);
    for (std::size_t r = 0; r < dim; ++r) {
        for (std::size_t c = 0; c < dim; ++c) {
            mat.pt_data[r * dim + c] = static_cast<float>(q[c * dim + r]);
        }
    }
    return mat;
}

float dot_product(const float* a, const float* b, std::size_t dim) noexcept {
    double acc = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(acc);
}

float l2_norm_sq(const float* a, std::size_t dim) noexcept {
    double acc = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double v = static_cast<double>(a[i]);
        acc += v * v;
    }
    return static_cast<float>(acc);
}

float l2_norm(const float* a, std::size_t dim) noexcept {
    return std::sqrt(l2_norm_sq(a, dim));
}

float l2_distance_sq(const float* a, const float* b, std::size_t dim) noexcept {
    double acc = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        acc += d * d;
    }
    return static_cast<float>(acc);
}

std::vector<float> compute_centroid(const float* data, std::size_t count, std::size_t dim) {
    if (dim == 0) {
        throw std::invalid_argument("dimension must be greater than zero");
    }
    std::vector<double> acc(dim, 0.0);
    if (count > 0) {
        for (std::size_t i = 0; i < count; ++i) {
            const float* row = data + i * dim;
            for (std::size_t d = 0; d < dim; ++d) {
                acc[d] += static_cast<double>(row[d]);
            }
        }
        const double inv = 1.0 / static_cast<double>(count);
        for (double& v : acc) {
            v *= inv;
        }
    }
    std::vector<float> centroid(dim);
    for (std::size_t d = 0; d < dim; ++d) {
        centroid[d] = static_cast<float>(acc[d]);
    }
    return centroid;
}

}
