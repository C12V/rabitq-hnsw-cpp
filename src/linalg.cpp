#include "rabitq/linalg.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>

#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace rabitq {

namespace {

inline void fwht_inplace(float* x, std::size_t n) noexcept {
    for (std::size_t len = 1; len < n; len <<= 1) {
        const std::size_t step = len << 1;
        for (std::size_t i = 0; i < n; i += step) {
            std::size_t j = 0;
#ifdef __AVX2__
            for (; j + 8 <= len; j += 8) {
                __m256 a = _mm256_loadu_ps(x + i + j);
                __m256 b = _mm256_loadu_ps(x + i + j + len);
                _mm256_storeu_ps(x + i + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(x + i + j + len, _mm256_sub_ps(a, b));
            }
#endif
            for (; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
    const float scale = static_cast<float>(1.0 / std::sqrt(static_cast<double>(n)));
    std::size_t i = 0;
#ifdef __AVX2__
    const __m256 vs = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
    }
#endif
    for (; i < n; ++i) {
        x[i] *= scale;
    }
}

inline void apply_signs(float* x, const std::uint8_t* signs, std::size_t n) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        if (signs[i]) {
            x[i] = -x[i];
        }
    }
}

std::uint64_t splitmix64_local(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

#ifdef __AVX2__
inline float hsum256_ps(__m256 v) noexcept {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(lo);
    __m128 sums = _mm_add_ps(lo, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

}

std::size_t next_power_of_two(std::size_t n) noexcept {
    if (n <= 1) {
        return 1;
    }
    std::size_t p = 1;
    while (p < n) {
        p <<= 1;
    }
    return p;
}

void OrthogonalMatrix::apply_pt(const float* in, float* out) const noexcept {
    const std::size_t n = dim;
    for (std::size_t r = 0; r < n; ++r) {
        out[r] = dot_product(pt_data.data() + r * n, in, n);
    }
}

void OrthogonalMatrix::apply_p(const float* in, float* out) const noexcept {
    const std::size_t n = dim;
    std::fill(out, out + n, 0.0f);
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

FWHTRotation make_fwht_rotation(std::size_t dim, std::uint64_t seed) {
    if (dim == 0) {
        throw std::invalid_argument("dimension must be greater than zero");
    }
    FWHTRotation rot;
    rot.dim = dim;
    rot.padded_dim = next_power_of_two(dim);
    rot.signs.resize(FWHTRotation::kRounds * rot.padded_dim);
    std::uint64_t st = seed ^ 0xd6e8feb86659fd93ULL;
    std::uint64_t bits = 0;
    std::size_t rem = 0;
    for (std::uint8_t& s : rot.signs) {
        if (rem == 0) {
            bits = splitmix64_local(st);
            rem = 64;
        }
        s = static_cast<std::uint8_t>(bits & 1ULL);
        bits >>= 1;
        --rem;
    }
    return rot;
}

void FWHTRotation::apply_forward_padded(const float* in, float* out) const noexcept {
    if (in != out) {
        std::memcpy(out, in, padded_dim * sizeof(float));
    }
    for (std::size_t r = 0; r < kRounds; ++r) {
        apply_signs(out, signs.data() + r * padded_dim, padded_dim);
        fwht_inplace(out, padded_dim);
    }
}

void FWHTRotation::apply_inverse_padded(const float* in, float* out) const noexcept {
    if (in != out) {
        std::memcpy(out, in, padded_dim * sizeof(float));
    }
    for (std::size_t r = kRounds; r-- > 0;) {
        fwht_inplace(out, padded_dim);
        apply_signs(out, signs.data() + r * padded_dim, padded_dim);
    }
}

void FWHTRotation::apply_forward(const float* in, float* out) const noexcept {
    std::memcpy(out, in, dim * sizeof(float));
    if (padded_dim > dim) {
        std::memset(out + dim, 0, (padded_dim - dim) * sizeof(float));
    }
    apply_forward_padded(out, out);
}

void FWHTRotation::apply_inverse(const float* in, float* out) const noexcept {
    if (padded_dim == dim) {
        apply_inverse_padded(in, out);
        return;
    }
    thread_local std::vector<float> buf;
    if (buf.size() < padded_dim) {
        buf.resize(padded_dim);
    }
    apply_inverse_padded(in, buf.data());
    std::memcpy(out, buf.data(), dim * sizeof(float));
}

void RotationTransform::apply_forward(const float* in, float* out) const noexcept {
    if (type == RotationType::FWHT) {
        fwht.apply_forward(in, out);
    } else {
        matrix.apply_pt(in, out);
    }
}

void RotationTransform::apply_inverse(const float* in, float* out) const noexcept {
    if (type == RotationType::FWHT) {
        fwht.apply_inverse(in, out);
    } else {
        matrix.apply_p(in, out);
    }
}

std::size_t RotationTransform::storage_bytes() const noexcept {
    if (type == RotationType::FWHT) {
        return fwht.signs.size() * sizeof(std::uint8_t);
    }
    return matrix.pt_data.size() * sizeof(float);
}

bool RotationTransform::valid() const noexcept {
    if (in_dim == 0 || out_dim == 0) {
        return false;
    }
    if (type == RotationType::FWHT) {
        return fwht.dim == in_dim && fwht.padded_dim == out_dim &&
               fwht.signs.size() == FWHTRotation::kRounds * out_dim;
    }
    return matrix.dim == in_dim && out_dim == in_dim &&
           matrix.pt_data.size() == in_dim * in_dim;
}

RotationTransform make_rotation(std::size_t dim, std::uint64_t seed, RotationType type) {
    if (dim == 0) {
        throw std::invalid_argument("dimension must be greater than zero");
    }
    if (type == RotationType::Householder && dim > 256) {
        type = RotationType::FWHT;
    }
    RotationTransform rt;
    rt.type = type;
    rt.in_dim = dim;
    if (type == RotationType::FWHT) {
        rt.fwht = make_fwht_rotation(dim, seed);
        rt.out_dim = rt.fwht.padded_dim;
    } else {
        rt.matrix = make_orthogonal_matrix(dim, seed);
        rt.out_dim = dim;
    }
    return rt;
}

float dot_product(const float* a, const float* b, std::size_t dim) noexcept {
    std::size_t i = 0;
#ifdef __AVX2__
    __m256 sum = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        sum = _mm256_add_ps(sum, _mm256_mul_ps(va, vb));
    }
    double acc = static_cast<double>(hsum256_ps(sum));
#else
    double acc = 0.0;
#endif
    for (; i < dim; ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(acc);
}

float l2_norm_sq(const float* a, std::size_t dim) noexcept {
    std::size_t i = 0;
#ifdef __AVX2__
    __m256 sum = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        sum = _mm256_add_ps(sum, _mm256_mul_ps(va, va));
    }
    double acc = static_cast<double>(hsum256_ps(sum));
#else
    double acc = 0.0;
#endif
    for (; i < dim; ++i) {
        const double v = static_cast<double>(a[i]);
        acc += v * v;
    }
    return static_cast<float>(acc);
}

float l2_norm(const float* a, std::size_t dim) noexcept {
    return std::sqrt(l2_norm_sq(a, dim));
}

float l2_distance_sq(const float* a, const float* b, std::size_t dim) noexcept {
    std::size_t i = 0;
#ifdef __AVX2__
    __m256 sum = _mm256_setzero_ps();
    for (; i + 8 <= dim; i += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        sum = _mm256_add_ps(sum, _mm256_mul_ps(d, d));
    }
    double acc = static_cast<double>(hsum256_ps(sum));
#else
    double acc = 0.0;
#endif
    for (; i < dim; ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        acc += d * d;
    }
    return static_cast<float>(acc);
}

float distance_by_metric(const float* a, const float* b, std::size_t dim, Metric metric) noexcept {
    if (metric == Metric::InnerProduct) {
        return -dot_product(a, b, dim);
    }
    return l2_distance_sq(a, b, dim);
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

KMeansResult kmeans_pp(const float* data, std::size_t count, std::size_t dim,
                       std::size_t k, std::size_t max_iters, std::uint64_t seed) {
    if (dim == 0 || k == 0 || count == 0) {
        throw std::invalid_argument("invalid kmeans_pp parameters");
    }
    const std::size_t nc = std::min(k, count);
    KMeansResult res;
    res.k = nc;
    res.dim = dim;
    res.centroids.resize(nc * dim, 0.0f);
    res.assignments.assign(count, 0u);

    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick_first(0, count - 1);
    const std::size_t first = pick_first(rng);
    std::memcpy(res.centroids.data(), data + first * dim, dim * sizeof(float));

    std::vector<double> min_dist(count, std::numeric_limits<double>::infinity());
    for (std::size_t c = 1; c < nc; ++c) {
        const float* last_center = res.centroids.data() + (c - 1) * dim;
        double sum_d = 0.0;
        for (std::size_t i = 0; i < count; ++i) {
            const double d = static_cast<double>(l2_distance_sq(data + i * dim, last_center, dim));
            if (d < min_dist[i]) {
                min_dist[i] = d;
            }
            sum_d += min_dist[i];
        }
        std::size_t chosen = c % count;
        if (sum_d > 0.0) {
            std::uniform_real_distribution<double> u(0.0, sum_d);
            double target = u(rng);
            double acc = 0.0;
            for (std::size_t i = 0; i < count; ++i) {
                acc += min_dist[i];
                if (acc >= target) {
                    chosen = i;
                    break;
                }
            }
        }
        std::memcpy(res.centroids.data() + c * dim, data + chosen * dim, dim * sizeof(float));
    }

    std::vector<double> sums(nc * dim, 0.0);
    std::vector<std::size_t> counts(nc, 0);

    for (std::size_t iter = 0; iter < max_iters; ++iter) {
        std::size_t changed = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const float* vec = data + i * dim;
            float best_d = std::numeric_limits<float>::infinity();
            std::uint32_t best_c = 0;
            for (std::size_t c = 0; c < nc; ++c) {
                const float d = l2_distance_sq(vec, res.centroids.data() + c * dim, dim);
                if (d < best_d) {
                    best_d = d;
                    best_c = static_cast<std::uint32_t>(c);
                }
            }
            if (res.assignments[i] != best_c) {
                res.assignments[i] = best_c;
                ++changed;
            }
        }

        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t c = res.assignments[i];
            ++counts[c];
            const float* vec = data + i * dim;
            double* dst = sums.data() + c * dim;
            for (std::size_t d = 0; d < dim; ++d) {
                dst[d] += static_cast<double>(vec[d]);
            }
        }

        for (std::size_t c = 0; c < nc; ++c) {
            if (counts[c] == 0) {
                const std::size_t fallback = pick_first(rng);
                std::memcpy(res.centroids.data() + c * dim, data + fallback * dim, dim * sizeof(float));
                continue;
            }
            const double inv = 1.0 / static_cast<double>(counts[c]);
            float* dst = res.centroids.data() + c * dim;
            const double* src = sums.data() + c * dim;
            for (std::size_t d = 0; d < dim; ++d) {
                dst[d] = static_cast<float>(src[d] * inv);
            }
        }

        if (changed == 0 && iter > 0) {
            break;
        }
    }

    return res;
}

}
