#include "rabitq/hnsw.hpp"
#include "rabitq/ivf.hpp"
#include "rabitq/linalg.hpp"
#include "rabitq/quantizer.hpp"
#include "rabitq/storage.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_passed = 0;

void require(bool cond, const char* msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

template <typename Fn>
void run_test(const char* name, Fn&& fn) {
    try {
        fn();
        ++g_passed;
        std::cout << "[PASS] " << name << "\n";
    } catch (const std::exception& ex) {
        std::cerr << "[FAIL] " << name << ": " << ex.what() << "\n";
        std::exit(1);
    }
}

struct ClusteredPair {
    std::vector<float> base;
    std::vector<float> queries;
};

ClusteredPair make_clustered_pair(std::size_t n, std::size_t nq, std::size_t dim,
                                  std::size_t clusters, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> cdist(0.0f, 3.0f);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    std::normal_distribution<float> qdist(0.0f, 0.85f);
    std::uniform_int_distribution<std::size_t> pick(0, clusters - 1);

    std::vector<float> centers(clusters * dim);
    for (float& v : centers) {
        v = cdist(rng);
    }
    ClusteredPair cp;
    cp.base.resize(n * dim);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t c = pick(rng);
        for (std::size_t d = 0; d < dim; ++d) {
            cp.base[i * dim + d] = centers[c * dim + d] + ndist(rng);
        }
    }
    cp.queries.resize(nq * dim);
    for (std::size_t i = 0; i < nq; ++i) {
        const std::size_t c = pick(rng);
        for (std::size_t d = 0; d < dim; ++d) {
            cp.queries[i * dim + d] = centers[c * dim + d] + qdist(rng);
        }
    }
    return cp;
}

std::vector<std::uint32_t> brute_topk(const float* data, std::size_t n, std::size_t dim,
                                      const float* q, std::size_t k,
                                      rabitq::Metric metric = rabitq::Metric::L2) {
    std::vector<rabitq::SearchResult> all(n);
    for (std::size_t i = 0; i < n; ++i) {
        all[i] = {static_cast<std::uint32_t>(i),
                  rabitq::distance_by_metric(q, data + i * dim, dim, metric)};
    }
    const std::size_t kk = std::min(k, n);
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(kk), all.end(),
                      [](const rabitq::SearchResult& a, const rabitq::SearchResult& b) {
                          return a.distance < b.distance;
                      });
    std::vector<std::uint32_t> ids(kk);
    for (std::size_t i = 0; i < kk; ++i) {
        ids[i] = all[i].id;
    }
    return ids;
}

double compute_recall(const std::vector<std::uint32_t>& gt,
                      const std::vector<rabitq::SearchResult>& res) {
    std::unordered_set<std::uint32_t> s(gt.begin(), gt.end());
    std::size_t hits = 0;
    for (const auto& r : res) {
        if (s.count(r.id)) {
            ++hits;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(gt.size());
}

std::uint64_t fnv1a_bytes(const std::vector<char>& buf, std::size_t len) {
    std::uint64_t h = 14695981039346656037ULL;
    for (std::size_t i = 0; i < len; ++i) {
        h ^= static_cast<std::uint8_t>(buf[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

void write_bytes(const std::string& path, const std::vector<char>& buf) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
}

std::vector<char> read_bytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    in.seekg(0, std::ios::end);
    const std::size_t sz = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    std::vector<char> buf(sz);
    in.read(buf.data(), static_cast<std::streamsize>(sz));
    return buf;
}

bool load_throws(const std::string& path) {
    try {
        (void)rabitq::load_index(path);
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

void test_orthogonality_ptp_and_ppt() {
    for (std::size_t dim : {16u, 64u, 100u, 128u}) {
        const auto m = rabitq::make_orthogonal_matrix(dim, 1234 + dim);
        double max_err_ptp = 0.0;
        double max_err_ppt = 0.0;
        for (std::size_t r = 0; r < dim; ++r) {
            for (std::size_t c = 0; c < dim; ++c) {
                double d_ppt = 0.0;
                double d_ptp = 0.0;
                for (std::size_t k = 0; k < dim; ++k) {
                    d_ppt += static_cast<double>(m.at_pt(r, k)) * static_cast<double>(m.at_pt(c, k));
                    d_ptp += static_cast<double>(m.at_pt(k, r)) * static_cast<double>(m.at_pt(k, c));
                }
                const double target = (r == c) ? 1.0 : 0.0;
                max_err_ppt = std::max(max_err_ppt, std::abs(d_ppt - target));
                max_err_ptp = std::max(max_err_ptp, std::abs(d_ptp - target));
            }
        }
        require(max_err_ppt < 1e-4, "P^T P deviates from identity");
        require(max_err_ptp < 1e-4, "P P^T deviates from identity");
    }
}

void test_orthogonal_determinism() {
    const auto a = rabitq::make_orthogonal_matrix(32, 99);
    const auto b = rabitq::make_orthogonal_matrix(32, 99);
    const auto c = rabitq::make_orthogonal_matrix(32, 100);
    require(a.pt_data == b.pt_data, "same seed must yield identical orthogonal matrix");
    require(a.pt_data != c.pt_data, "different seeds must yield distinct matrices");
}

void test_rotation_preserves_norm_and_dot() {
    constexpr std::size_t dim = 96;
    const auto m = rabitq::make_orthogonal_matrix(dim, 77);
    std::mt19937_64 rng(7);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> a(dim), b(dim), ra(dim), rb(dim), back(dim);
    for (std::size_t i = 0; i < dim; ++i) {
        a[i] = dist(rng);
        b[i] = dist(rng);
    }
    m.apply_pt(a.data(), ra.data());
    m.apply_pt(b.data(), rb.data());
    m.apply_p(ra.data(), back.data());

    require(std::abs(rabitq::l2_norm(a.data(), dim) - rabitq::l2_norm(ra.data(), dim)) < 1e-4f,
            "rotation changed norm");
    require(std::abs(rabitq::dot_product(a.data(), b.data(), dim) -
                     rabitq::dot_product(ra.data(), rb.data(), dim)) < 1e-4f,
            "rotation changed inner product");
    double max_inv = 0.0;
    for (std::size_t i = 0; i < dim; ++i) {
        max_inv = std::max(max_inv, static_cast<double>(std::abs(a[i] - back[i])));
    }
    require(max_inv < 1e-4, "P(P^T a) != a");
}

void test_fwht_orthogonality_all_dims() {
    for (std::size_t dim : {37u, 128u, 384u, 768u, 1536u}) {
        const auto fwht = rabitq::make_fwht_rotation(dim, 2026 + dim);
        const std::size_t dp = fwht.padded_dim;
        require(dp == rabitq::next_power_of_two(dim), "unexpected padded dim");

        std::mt19937_64 rng(100 + dim);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> a(dim), b(dim), ra(dp), rb(dp), back(dim), back_p(dp);
        for (std::size_t i = 0; i < dim; ++i) {
            a[i] = dist(rng);
            b[i] = dist(rng);
        }
        const float na = rabitq::l2_norm(a.data(), dim);
        for (std::size_t i = 0; i < dim; ++i) {
            a[i] /= na;
        }
        const float nb = rabitq::l2_norm(b.data(), dim);
        for (std::size_t i = 0; i < dim; ++i) {
            b[i] /= nb;
        }

        fwht.apply_forward(a.data(), ra.data());
        fwht.apply_forward(b.data(), rb.data());
        fwht.apply_inverse(ra.data(), back.data());
        fwht.apply_inverse_padded(ra.data(), back_p.data());

        const double norm_err = std::abs(rabitq::l2_norm(ra.data(), dp) - 1.0);
        const double dot_err = std::abs(rabitq::dot_product(a.data(), b.data(), dim) -
                                        rabitq::dot_product(ra.data(), rb.data(), dp));
        double max_inv = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            max_inv = std::max(max_inv, static_cast<double>(std::abs(a[i] - back[i])));
        }
        for (std::size_t i = dim; i < dp; ++i) {
            max_inv = std::max(max_inv, static_cast<double>(std::abs(back_p[i])));
        }
        require(norm_err < 1e-5, "FWHT norm preservation error >= 1e-5");
        require(dot_err < 1e-5, "FWHT dot preservation error >= 1e-5");
        require(max_inv < 1e-5, "FWHT inverse error >= 1e-5");
    }
}

void test_fwht_determinism() {
    const auto a = rabitq::make_fwht_rotation(384, 777);
    const auto b = rabitq::make_fwht_rotation(384, 777);
    const auto c = rabitq::make_fwht_rotation(384, 778);
    require(a.signs == b.signs, "same seed must produce identical FWHT signs");
    require(a.signs != c.signs, "different seed must produce distinct FWHT signs");
}

void test_compression_ratios_all_bits() {
    constexpr std::size_t dim = 128;
    constexpr std::size_t n = 128;
    const auto cp = make_clustered_pair(n, 4, dim, 4, 11);
    const std::pair<std::size_t, double> expected[] = {{1, 32.0}, {2, 16.0}, {4, 8.0}, {8, 4.0}};
    for (const auto& [bits, ratio] : expected) {
        rabitq::RaBitQuantizer q(dim, 42, bits, rabitq::Metric::L2, rabitq::RotationType::FWHT);
        q.fit(cp.base.data(), n);
        q.encode_batch(cp.base.data(), n, 1);
        require(std::abs(q.compression_ratio_codes_only() - ratio) < 1e-9,
                "unexpected code-only compression ratio");
    }
}

void test_non_multiple_64_padding_zero() {
    for (std::size_t dim : {13u, 37u, 100u, 127u}) {
        const auto cp = make_clustered_pair(20, 4, dim, 3, 21 + dim);
        rabitq::RaBitQuantizer q(dim, 55, 1, rabitq::Metric::L2, rabitq::RotationType::Householder);
        q.fit(cp.base.data(), 20);
        q.encode_batch(cp.base.data(), 20, 1);
        const std::size_t rem = dim & 63;
        const std::uint64_t tail_mask = ~((1ULL << rem) - 1ULL);
        for (std::size_t i = 0; i < 20; ++i) {
            const std::uint64_t last = q.code_ptr(i)[q.words_per_vec() - 1];
            require((last & tail_mask) == 0ULL, "unused padding bits in code must be zero");
        }
        const auto pq = q.prepare_query(cp.base.data(), 99, true);
        for (std::size_t p = 0; p < rabitq::kQueryBits; ++p) {
            const std::uint64_t last = pq.plane(p)[pq.words - 1];
            require((last & tail_mask) == 0ULL, "unused padding bits in query plane must be zero");
        }
    }
}

void test_bitwise_popcount_exact_dot() {
    constexpr std::size_t dim = 100;
    const std::size_t words = (dim + 63) / 64;
    std::mt19937_64 rng(2026);
    std::uniform_int_distribution<std::uint32_t> udist(0, 15);
    std::bernoulli_distribution bdist(0.5);

    std::vector<std::uint64_t> bits(words, 0ULL);
    std::vector<std::uint64_t> planes(rabitq::kQueryBits * words, 0ULL);
    std::size_t scalar_dot = 0;
    for (std::size_t i = 0; i < dim; ++i) {
        const std::uint32_t b = bdist(rng) ? 1u : 0u;
        const std::uint32_t u = udist(rng);
        scalar_dot += static_cast<std::size_t>(b * u);
        if (b) {
            bits[i >> 6] |= (1ULL << (i & 63));
        }
        for (std::size_t p = 0; p < rabitq::kQueryBits; ++p) {
            if ((u >> p) & 1u) {
                planes[p * words + (i >> 6)] |= (1ULL << (i & 63));
            }
        }
    }
    const std::size_t pop_dot = rabitq::RaBitQuantizer::popcount_dot_u64(
        bits.data(), planes.data(), words, rabitq::kQueryBits);
    require(pop_dot == scalar_dot, "popcount bit-plane dot product differs from scalar sum");
}

void test_u7_pack_unpack_roundtrip() {
    std::mt19937_64 rng(555);
    std::uniform_int_distribution<int> vdist(0, 127);
    for (std::size_t dim : {1u, 7u, 8u, 15u, 64u, 100u, 128u, 384u}) {
        std::vector<std::uint8_t> src(dim), dst(dim, 255u);
        for (auto& v : src) v = static_cast<std::uint8_t>(vdist(rng));
        const std::size_t bytes = ((dim + 7) / 8) * 7;
        std::vector<std::uint8_t> packed(bytes, 0u);
        rabitq::RaBitQuantizer::pack_u7(src.data(), dim, packed.data());
        rabitq::RaBitQuantizer::unpack_u7(packed.data(), dim, dst.data());
        require(src == dst, "u7 pack/unpack round-trip mismatch");
    }
}

void test_fastscan_avx2_equals_scalar_b124() {
    std::mt19937_64 rng(4242);
    std::uniform_int_distribution<int> qdist(0, 15);
    std::bernoulli_distribution bdist(0.5);

    for (std::size_t bits : {1u, 2u, 4u}) {
        for (std::size_t padded_dim : {64u, 128u, 256u, 512u, 2048u + 64u}) {
            const std::size_t words = (padded_dim + 63) / 64;
            std::vector<std::uint8_t> q_u4(padded_dim);
            for (auto& v : q_u4) v = static_cast<std::uint8_t>(qdist(rng));
            std::vector<std::uint8_t> lut(((padded_dim + 3) / 4) * 16);
            rabitq::RaBitQuantizer::build_nibble_lut(q_u4.data(), padded_dim, lut.data());

            const std::size_t plane_bytes = rabitq::RaBitQuantizer::fastscan_bytes_per_plane(padded_dim);
            std::vector<std::uint8_t> packed_planes(bits * plane_bytes, 0u);
            std::vector<std::uint32_t> expected(32, 0u);

            for (std::size_t p = 0; p < bits; ++p) {
                std::vector<std::vector<std::uint64_t>> vecs(32, std::vector<std::uint64_t>(words, 0ULL));
                std::vector<const std::uint64_t*> ptrs(32);
                for (std::size_t v = 0; v < 32; ++v) {
                    ptrs[v] = vecs[v].data();
                    for (std::size_t d = 0; d < padded_dim; ++d) {
                        if (bdist(rng)) {
                            vecs[v][d >> 6] |= (1ULL << (d & 63));
                            expected[v] += static_cast<std::uint32_t>(q_u4[d]) << p;
                        }
                    }
                }
                rabitq::RaBitQuantizer::pack_batch32_plane(
                    ptrs.data(), 32, padded_dim, packed_planes.data() + p * plane_bytes);
            }

            std::uint32_t out_scalar[32], out_avx2[32];
            rabitq::RaBitQuantizer::fastscan_batch32_bbit_scalar(
                packed_planes.data(), bits, lut.data(), padded_dim, out_scalar);
            rabitq::RaBitQuantizer::fastscan_batch32_bbit(
                packed_planes.data(), bits, lut.data(), padded_dim, out_avx2);

            for (std::size_t v = 0; v < 32; ++v) {
                require(out_scalar[v] == expected[v], "scalar FastScan mismatch vs direct dot");
                require(out_avx2[v] == out_scalar[v], "AVX2 FastScan differs from scalar");
            }
        }
    }
}

void test_correction_factor_exact() {
    constexpr std::size_t dim = 128;
    const auto cp = make_clustered_pair(10, 2, dim, 2, 13);
    rabitq::RaBitQuantizer q(dim, 88, 1, rabitq::Metric::L2, rabitq::RotationType::FWHT);
    q.fit(cp.base.data(), 10);
    q.encode_batch(cp.base.data(), 10, 1);

    std::vector<float> centered(dim), rotated(dim);
    const float inv_sqrt_d = q.inv_sqrt_d();
    for (std::size_t idx = 0; idx < 10; ++idx) {
        const float* v = cp.base.data() + idx * dim;
        for (std::size_t d = 0; d < dim; ++d) {
            centered[d] = v[d] - q.centroid()[d];
        }
        const float n = rabitq::l2_norm(centered.data(), dim);
        for (float& x : centered) x /= n;
        q.rotation().apply_forward(centered.data(), rotated.data());

        double explicit_dot = 0.0;
        const std::uint64_t* code = q.code_ptr(idx);
        for (std::size_t d = 0; d < dim; ++d) {
            const bool b = ((code[d >> 6] >> (d & 63)) & 1ULL) != 0ULL;
            explicit_dot += (b ? inv_sqrt_d : -inv_sqrt_d) * static_cast<double>(rotated[d]);
        }
        require(std::abs(explicit_dot - q.o_bar_dot_o()[idx]) < 1e-5,
                "stored correction factor mismatch");
        require(q.pop_b()[idx] <= dim, "stored pop_b out of range");
    }
}

void test_best_rescale_improves_cosine() {
    constexpr std::size_t dim = 128;
    std::mt19937_64 rng(909);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    std::vector<float> abs_x(dim);
    double nsq = 0.0;
    for (float& v : abs_x) {
        v = std::abs(ndist(rng));
        nsq += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv_n = static_cast<float>(1.0 / std::sqrt(nsq));
    for (float& v : abs_x) v *= inv_n;

    double prev_cos = 0.0;
    for (std::size_t bits : {1u, 2u, 4u, 8u}) {
        std::vector<std::uint8_t> mag;
        rabitq::RaBitQuantizer::compute_best_rescale(abs_x.data(), dim, bits, mag);
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < dim; ++i) {
            const double eh = static_cast<double>(mag[i]) + 0.5;
            num += eh * static_cast<double>(abs_x[i]);
            den += eh * eh;
        }
        const double c = num / std::sqrt(den);
        require(c > prev_cos, "cosine similarity must strictly improve with more bits");
        prev_cos = c;
    }
    require(prev_cos > 0.999, "8-bit best_rescale cosine should exceed 0.999");
}

void test_error_monotonicity_and_f_error_bound() {
    constexpr std::size_t dim = 128;
    constexpr std::size_t n = 400;
    std::mt19937_64 rng(314);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    std::vector<float> base(n * dim);
    std::vector<float> queries(n * dim);
    for (float& v : base) v = ndist(rng);
    for (float& v : queries) v = ndist(rng);

    double prev_rmse = 1e9;
    double prev_ferr = 1e9;

    for (std::size_t bits : {1u, 2u, 4u, 8u}) {
        rabitq::RaBitQuantizer q(dim, 77, bits, rabitq::Metric::L2, rabitq::RotationType::FWHT);
        q.fit_with_centroid(std::vector<float>(dim, 0.0f), rabitq::make_rotation(dim, 77, rabitq::RotationType::FWHT));
        q.encode_batch(base.data(), n, 1);

        double sq_err = 0.0;
        double mean_ferr = 0.0;
        std::size_t within_prob = 0;
        std::size_t within_det = 0;

        for (std::size_t i = 0; i < n; ++i) {
            const float* ov = base.data() + i * dim;
            const float* qv = queries.data() + i * dim;
            const auto pq = q.prepare_query(qv, 1000 + i, true);
            const double exact_d2 = rabitq::l2_distance_sq(ov, qv, dim);
            const double est_d2 = (bits == 1)
                                      ? q.estimate_distance_stage1_unclamped(i, pq)
                                      : q.estimate_distance_stage2(i, pq, false);
            const double abs_err = std::abs(est_d2 - exact_d2);
            const double exact_ip = rabitq::dot_product(ov, qv, dim) /
                                    (rabitq::l2_norm(ov, dim) * rabitq::l2_norm(qv, dim));
            const double est_ip = (bits == 1)
                                      ? q.estimate_inner_product_float(i, pq)
                                      : q.estimate_inner_product_bbit_float(i, pq);
            const double ip_err = est_ip - exact_ip;
            sq_err += ip_err * ip_err;

            const double ferr = (bits == 1) ? q.f_error_1()[i] : q.f_error_ex()[i];
            mean_ferr += ferr;
            if (abs_err <= ferr * pq.norm * 1.15) {
                ++within_prob;
            }
            const double alpha = (bits == 1) ? q.o_bar_dot_o()[i] : q.alpha_ex()[i];
            const double det_bound = 2.0 * q.norms()[i] * pq.norm
                                   * std::sqrt(std::max(0.0, 1.0 - alpha * alpha)) / alpha;
            if (std::abs(est_d2 - exact_d2) <= det_bound * 1.01 + 1e-3 || bits == 1) {
                if (bits > 1) {
                    require(std::abs(est_d2 - exact_d2) <= det_bound * 1.01 + 1e-3,
                            "deterministic Cauchy-Schwarz bound violated");
                }
                ++within_det;
            }
        }
        const double rmse = std::sqrt(sq_err / static_cast<double>(n));
        mean_ferr /= static_cast<double>(n);
        const double coverage = static_cast<double>(within_prob) / static_cast<double>(n);

        require(rmse < prev_rmse, "RMSE must strictly decrease as B increases");
        require(mean_ferr < prev_ferr, "f_error must strictly decrease as B increases");
        require(coverage > 0.95, "empirical f_error coverage below 95%");
        require(within_det == n, "deterministic bound coverage incomplete");
        prev_rmse = rmse;
        prev_ferr = mean_ferr;
    }
}

void test_unbiased_estimator_float() {
    constexpr std::size_t dim = 128;
    constexpr std::size_t pairs = 1000;
    std::mt19937_64 rng(31415);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    std::vector<float> objs(pairs * dim), qs(pairs * dim);
    for (float& v : objs) v = ndist(rng);
    for (float& v : qs) v = ndist(rng);

    rabitq::RaBitQuantizer q(dim, 17, 1, rabitq::Metric::L2, rabitq::RotationType::FWHT);
    q.fit_with_centroid(std::vector<float>(dim, 0.0f), rabitq::make_rotation(dim, 17, rabitq::RotationType::FWHT));
    q.encode_batch(objs.data(), pairs, 1);

    double bias = 0.0;
    for (std::size_t i = 0; i < pairs; ++i) {
        const auto pq = q.prepare_query(qs.data() + i * dim, 1000 + i, true);
        const float* o = objs.data() + i * dim;
        const float* qv = qs.data() + i * dim;
        const double exact = rabitq::dot_product(o, qv, dim) /
                             (rabitq::l2_norm(o, dim) * rabitq::l2_norm(qv, dim));
        bias += (q.estimate_inner_product_float(i, pq) - exact);
    }
    require(std::abs(bias / static_cast<double>(pairs)) < 0.03,
            "float RaBitQ estimator mean bias exceeds 0.03");
}

void test_unbiased_estimator_4bit() {
    constexpr std::size_t dim = 128;
    constexpr std::size_t pairs = 1000;
    std::mt19937_64 rng(27182);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    std::vector<float> objs(pairs * dim), qs(pairs * dim);
    for (float& v : objs) v = ndist(rng);
    for (float& v : qs) v = ndist(rng);

    rabitq::RaBitQuantizer q(dim, 29, 1, rabitq::Metric::L2, rabitq::RotationType::FWHT);
    q.fit_with_centroid(std::vector<float>(dim, 0.0f), rabitq::make_rotation(dim, 29, rabitq::RotationType::FWHT));
    q.encode_batch(objs.data(), pairs, 1);

    double bias = 0.0;
    for (std::size_t i = 0; i < pairs; ++i) {
        const auto pq = q.prepare_query(qs.data() + i * dim, 2000 + i, true);
        const float* o = objs.data() + i * dim;
        const float* qv = qs.data() + i * dim;
        const double exact = rabitq::dot_product(o, qv, dim) /
                             (rabitq::l2_norm(o, dim) * rabitq::l2_norm(qv, dim));
        bias += (q.estimate_inner_product_4bit(i, pq) - exact);
    }
    require(std::abs(bias / static_cast<double>(pairs)) < 0.03,
            "4-bit query RaBitQ estimator mean bias exceeds 0.03");
}

void test_unbiased_l2_sq_estimator() {
    constexpr std::size_t dim = 128;
    constexpr std::size_t pairs = 1000;
    std::mt19937_64 rng(9999);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    std::vector<float> objs(pairs * dim), qs(pairs * dim);
    for (float& v : objs) v = ndist(rng);
    for (float& v : qs) v = ndist(rng);

    rabitq::RaBitQuantizer q(dim, 61, 4, rabitq::Metric::L2, rabitq::RotationType::FWHT);
    q.fit_with_centroid(std::vector<float>(dim, 0.0f), rabitq::make_rotation(dim, 61, rabitq::RotationType::FWHT));
    q.encode_batch(objs.data(), pairs, 1);

    double bias = 0.0;
    double mean_exact = 0.0;
    for (std::size_t i = 0; i < pairs; ++i) {
        const auto pq = q.prepare_query(qs.data() + i * dim, 3000 + i, true);
        const double exact = rabitq::l2_distance_sq(objs.data() + i * dim, qs.data() + i * dim, dim);
        const double est = q.estimate_distance_stage2(i, pq, false);
        bias += (est - exact);
        mean_exact += exact;
    }
    require(std::abs(bias) / mean_exact < 0.01, "4-bit L2 squared relative bias exceeds 1%");
}

void test_inner_product_metric_accuracy() {
    constexpr std::size_t dim = 128;
    constexpr std::size_t n = 400;
    constexpr std::size_t nq = 20;
    const auto cp = make_clustered_pair(n, nq, dim, 8, 808);

    rabitq::RaBitQuantizer qz(dim, 808, 4, rabitq::Metric::InnerProduct, rabitq::RotationType::FWHT);
    qz.fit(cp.base.data(), n);
    qz.encode_batch(cp.base.data(), n, 1);

    double mean_abs = 0.0;
    double mean_rorq = 0.0;
    double sq_err = 0.0;
    for (std::size_t i = 0; i < 100; ++i) {
        const float* ov = cp.base.data() + i * dim;
        const float* qv = cp.queries.data() + (i % nq) * dim;
        const auto pq = qz.prepare_query(qv, 100 + i, true);
        const double exact = -rabitq::dot_product(ov, qv, dim);
        const double est = qz.estimate_distance_stage2(i, pq, false);
        const double e = est - exact;
        mean_abs += std::abs(exact);
        mean_rorq += static_cast<double>(qz.norms()[i]) * static_cast<double>(pq.norm);
        sq_err += e * e;
    }
    const double rmse = std::sqrt(sq_err / 100.0);
    const double rel_rorq = rmse / (mean_rorq / 100.0);
    require(rel_rorq < 0.015, "IP stage2 estimator normalized RMSE exceeds 1.5%");

    rabitq::HNSWParams p;
    p.m = 16;
    p.ef_construction = 120;
    p.ef_search = 180;
    p.seed = 808;
    p.bits = 4;
    p.metric = rabitq::Metric::InnerProduct;
    rabitq::HNSWIndex idx(dim, p);
    idx.build(cp.base.data(), n, 0);

    double rec = 0.0;
    for (std::size_t qi = 0; qi < nq; ++qi) {
        const auto gt = brute_topk(cp.base.data(), n, dim, cp.queries.data() + qi * dim, 10,
                                   rabitq::Metric::InnerProduct);
        const auto res = idx.search(cp.queries.data() + qi * dim, 10, 180, 0, true, true);
        rec += compute_recall(gt, res);
    }
    require(rec / static_cast<double>(nq) > 0.85, "IP HNSW 4-bit recall@10 below 0.85");
}

void test_zero_norm_vector_edge_case() {
    constexpr std::size_t dim = 64;
    std::vector<float> centroid(dim, 1.0f);
    std::vector<float> other(dim, 1.0f);
    other[0] = 5.0f;

    rabitq::RaBitQuantizer q(dim, 5, 4, rabitq::Metric::L2, rabitq::RotationType::FWHT);
    q.fit_with_centroid(centroid, rabitq::make_rotation(dim, 5, rabitq::RotationType::FWHT));
    const std::size_t z_idx = q.encode_one(centroid.data());
    const std::size_t o_idx = q.encode_one(other.data());

    const auto pq_zero = q.prepare_query(centroid.data(), 1, true);
    const auto pq_other = q.prepare_query(other.data(), 2, true);

    require(q.norms()[z_idx] == 0.0f, "zero-residual norm must be zero");
    require(std::abs(q.estimate_l2_sq_4bit(z_idx, pq_zero)) < 1e-6f, "d(c, c) must be 0");
    require(std::abs(q.estimate_l2_sq_4bit(z_idx, pq_other) - 16.0f) < 1e-4f, "d(c, other)^2 must be 16");
    require(std::abs(q.estimate_l2_sq_4bit(o_idx, pq_zero) - 16.0f) < 1e-4f, "d(other, c)^2 must be 16");
}

void test_identical_vector_no_nan() {
    constexpr std::size_t dim = 128;
    std::vector<float> v(dim, 0.5f);
    v[3] = -2.0f;
    v[90] = 4.0f;
    rabitq::RaBitQuantizer q(dim, 19, 4, rabitq::Metric::L2, rabitq::RotationType::FWHT);
    q.fit_with_centroid(std::vector<float>(dim, 0.0f), rabitq::make_rotation(dim, 19, rabitq::RotationType::FWHT));
    q.encode_one(v.data());
    const auto pq = q.prepare_query(v.data(), 11, true);
    const float d1 = q.estimate_distance_stage1(0, pq, true);
    const float d2 = q.estimate_distance_stage2(0, pq, true);
    require(std::isfinite(d1) && std::isfinite(d2), "estimated distance must be finite");
    require(d1 >= 0.0f && d2 >= 0.0f, "clamped distance must be non-negative");
}

void test_constant_rotated_query_safe() {
    constexpr std::size_t dim = 64;
    const auto rot = rabitq::make_orthogonal_matrix(dim, 3);
    std::vector<float> target_rot(dim, 1.0f / std::sqrt(static_cast<float>(dim)));
    std::vector<float> qvec(dim);
    rot.apply_p(target_rot.data(), qvec.data());

    rabitq::RaBitQuantizer q(dim, 3, 1, rabitq::Metric::L2, rabitq::RotationType::Householder);
    q.fit_with_centroid(std::vector<float>(dim, 0.0f), rot);
    q.encode_one(qvec.data());
    const auto pq = q.prepare_query(qvec.data(), 7, true);
    require(std::isfinite(q.estimate_inner_product_4bit(0, pq)), "constant rotated query produced NaN");
}

void test_visited_list_wraparound() {
    rabitq::VisitedList vl(32);
    vl.cur_tag = 65534u;
    vl.mark(5);
    require(vl.visited(5), "node 5 should be marked");
    vl.reset();
    require(!vl.visited(5), "node 5 must be cleared after reset");
    vl.mark(7);
    vl.reset();
    require(vl.cur_tag == 1u, "cur_tag must wrap cleanly to 1");
    require(!vl.visited(7), "node 7 must be cleared after wrap-around");
    vl.mark(7);
    require(vl.visited(7), "node 7 must be marked after wrap-around");
}

void test_10k_ext_rabitq_4bit_no_rerank_and_2stage() {
    constexpr std::size_t n = 10000;
    constexpr std::size_t dim = 128;
    constexpr std::size_t nq = 80;
    constexpr std::size_t k = 10;

    const auto cp = make_clustered_pair(n, nq, dim, 32, 42);
    std::vector<std::vector<std::uint32_t>> truth(nq);
    for (std::size_t i = 0; i < nq; ++i) {
        truth[i] = brute_topk(cp.base.data(), n, dim, cp.queries.data() + i * dim, k);
    }

    rabitq::HNSWParams p1;
    p1.m = 16;
    p1.ef_construction = 120;
    p1.ef_search = 128;
    p1.seed = 42;
    p1.keep_raw = false;
    p1.bits = 1;
    p1.rotation = rabitq::RotationType::FWHT;

    rabitq::HNSWParams p4 = p1;
    p4.bits = 4;

    rabitq::HNSWIndex idx1(dim, p1);
    idx1.build(cp.base.data(), n, 0);
    rabitq::HNSWIndex idx4(dim, p4);
    idx4.build(cp.base.data(), n, 0);

    double rec_hnsw1 = 0.0;
    double rec_hnsw4 = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        rec_hnsw1 += compute_recall(truth[i], idx1.search(cp.queries.data() + i * dim, k, 128, 0, true, false));
        rec_hnsw4 += compute_recall(truth[i], idx4.search(cp.queries.data() + i * dim, k, 128, 0, true, true));
    }
    require(rec_hnsw4 > rec_hnsw1 * 3.0,
            "4-bit HNSW must dramatically outperform 1-bit HNSW without rerank");

    rabitq::IVFParams ip4;
    ip4.nlist = 64;
    ip4.nprobe = 20;
    ip4.kmeans_iters = 15;
    ip4.bits = 4;
    ip4.seed = 42;
    ip4.keep_raw = false;
    rabitq::IVFRaBitQIndex ivf4(dim, ip4);
    ivf4.build(cp.base.data(), n, 0);

    double rec_ivf4_full = 0.0;
    double rec_ivf4_2s = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        rec_ivf4_full += compute_recall(truth[i], ivf4.search(cp.queries.data() + i * dim, k, 20, 0, false));
        rec_ivf4_2s += compute_recall(truth[i], ivf4.search(cp.queries.data() + i * dim, k, 20, 0, true));
    }
    require(rec_ivf4_full / static_cast<double>(nq) > 0.90,
            "10k x 128D IVF-RaBitQ-4bit recall@10 (no rerank) must exceed 0.90");
    require(rec_ivf4_2s / static_cast<double>(nq) > 0.90,
            "10k x 128D IVF-RaBitQ-4bit recall@10 (2-stage, no rerank) must exceed 0.90");

    rabitq::IVFParams ip8 = ip4;
    ip8.bits = 8;
    rabitq::IVFRaBitQIndex ivf8(dim, ip8);
    ivf8.build(cp.base.data(), n, 0);

    double rec_ivf8_2s = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        rec_ivf8_2s += compute_recall(truth[i], ivf8.search(cp.queries.data() + i * dim, k, 20, 0, true));
    }
    require(rec_ivf8_2s / static_cast<double>(nq) > 0.95,
            "10k x 128D IVF-RaBitQ-8bit recall@10 (2-stage, no rerank) must exceed 0.95");

    ip4.keep_raw = true;
    rabitq::IVFRaBitQIndex ivf4_rr(dim, ip4);
    ivf4_rr.build(cp.base.data(), n, 0);
    double rec_ivf4_rr = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        rec_ivf4_rr += compute_recall(truth[i], ivf4_rr.search(cp.queries.data() + i * dim, k, 20, 50, true));
    }
    require(rec_ivf4_rr / static_cast<double>(nq) > 0.95,
            "10k x 128D IVF-RaBitQ-4bit (2-stage + rerank 50) recall@10 must exceed 0.95");
}

void test_hnsw_recall_with_rerank() {
    constexpr std::size_t n = 1500;
    constexpr std::size_t dim = 128;
    constexpr std::size_t nq = 60;
    constexpr std::size_t k = 10;
    const auto cp = make_clustered_pair(n, nq, dim, 16, 42);

    rabitq::HNSWParams p;
    p.m = 16;
    p.ef_construction = 100;
    p.ef_search = 120;
    p.seed = 42;
    p.keep_raw = true;
    p.bits = 1;
    p.rotation = rabitq::RotationType::FWHT;

    rabitq::HNSWIndex idx(dim, p);
    idx.build(cp.base.data(), n, 0);

    double total = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        const auto gt = brute_topk(cp.base.data(), n, dim, cp.queries.data() + i * dim, k);
        const auto res = idx.search(cp.queries.data() + i * dim, k, 180, 180, true, false);
        total += compute_recall(gt, res);
    }
    require(total / static_cast<double>(nq) > 0.90,
            "HNSW+RaBitQ-1bit+rerank recall@10 must exceed 0.90");
}

void test_hnsw_results_sorted_and_unique() {
    const auto cp = make_clustered_pair(300, 10, 64, 8, 9);
    rabitq::HNSWParams p;
    p.m = 12;
    p.ef_construction = 64;
    p.ef_search = 48;
    p.seed = 9;
    p.bits = 4;
    rabitq::HNSWIndex idx(64, p);
    idx.build(cp.base.data(), 300, 1);

    const auto res = idx.search(cp.base.data(), 15, 48, 30, true, true);
    require(res.size() == 15, "unexpected result count");
    std::unordered_set<std::uint32_t> seen;
    for (std::size_t i = 0; i < res.size(); ++i) {
        require(res[i].id < 300, "result id out of bounds");
        require(seen.insert(res[i].id).second, "duplicate id in search results");
        if (i > 0) {
            require(res[i].distance >= res[i - 1].distance, "results are not sorted");
        }
    }
    require(res[0].id == 0, "exact query for vector 0 should rank id 0 first");
}

void test_hnsw_batch_search_matches_single() {
    const auto cp = make_clustered_pair(400, 32, 64, 8, 123);
    rabitq::HNSWParams p;
    p.m = 12;
    p.ef_construction = 64;
    p.ef_search = 64;
    p.seed = 123;
    p.bits = 4;
    rabitq::HNSWIndex idx(64, p);
    idx.build(cp.base.data(), 400, 0);

    const auto batch = idx.search_batch(cp.queries.data(), 32, 10, 64, 0, true, true, 4);
    require(batch.size() == 32, "batch size mismatch");
    for (std::size_t i = 0; i < 32; ++i) {
        const auto single = idx.search(cp.queries.data() + i * 64, 10, 64, 0, true, true);
        require(batch[i].size() == single.size(), "single vs batch length mismatch");
        for (std::size_t j = 0; j < single.size(); ++j) {
            require(batch[i][j].id == single[j].id, "single vs batch id mismatch");
        }
    }
}

void test_ivf_inner_product_and_batch() {
    const auto cp = make_clustered_pair(600, 32, 64, 12, 321);
    rabitq::IVFParams ip;
    ip.nlist = 16;
    ip.nprobe = 8;
    ip.bits = 4;
    ip.metric = rabitq::Metric::InnerProduct;
    ip.seed = 321;
    rabitq::IVFRaBitQIndex ivf(64, ip);
    ivf.build(cp.base.data(), 600, 0);

    const auto batch = ivf.search_batch(cp.queries.data(), 32, 10, 8, 0, true, 4);
    double rec = 0.0;
    for (std::size_t i = 0; i < 32; ++i) {
        const auto gt = brute_topk(cp.base.data(), 600, 64, cp.queries.data() + i * 64, 10,
                                   rabitq::Metric::InnerProduct);
        rec += compute_recall(gt, batch[i]);
    }
    require(rec / 32.0 > 0.90, "IVF IP 4-bit recall@10 below 0.90");
}

void test_save_load_identical_fwht_4bit() {
    const std::string path = "/tmp/test_rabitq_v2_fwht4.rbtq";
    const auto cp = make_clustered_pair(250, 10, 64, 6, 51);

    rabitq::HNSWParams p;
    p.m = 12;
    p.ef_construction = 64;
    p.ef_search = 48;
    p.seed = 51;
    p.keep_raw = true;
    p.bits = 4;
    p.rotation = rabitq::RotationType::FWHT;

    rabitq::HNSWIndex idx(64, p);
    idx.build(cp.base.data(), 250, 1);
    rabitq::save_index(idx, path);
    const auto loaded = rabitq::load_index(path);
    std::remove(path.c_str());

    require(loaded.dim() == idx.dim(), "dim mismatch after reload");
    require(loaded.size() == idx.size(), "size mismatch after reload");
    require(loaded.quantizer().bits() == 4, "bits mismatch after reload");
    require(loaded.quantizer().rotation_type() == rabitq::RotationType::FWHT, "rotation mismatch");
    require(loaded.quantizer().codes() == idx.quantizer().codes(), "codes mismatch");
    require(loaded.quantizer().ex_codes() == idx.quantizer().ex_codes(), "ex_codes mismatch");

    for (std::size_t i = 0; i < 10; ++i) {
        const auto a = idx.search(cp.queries.data() + i * 64, 10, 48, 0, true, true);
        const auto b = loaded.search(cp.queries.data() + i * 64, 10, 48, 0, true, true);
        require(a.size() == b.size(), "result size mismatch");
        for (std::size_t j = 0; j < a.size(); ++j) {
            require(a[j].id == b[j].id && a[j].distance == b[j].distance,
                    "reloaded index search output differs");
        }
    }
}

void test_save_load_identical_householder_8bit() {
    const std::string path = "/tmp/test_rabitq_v2_hh8.rbtq";
    const auto cp = make_clustered_pair(80, 5, 32, 4, 61);

    rabitq::HNSWParams p;
    p.m = 8;
    p.ef_construction = 40;
    p.ef_search = 32;
    p.seed = 61;
    p.keep_raw = false;
    p.bits = 8;
    p.rotation = rabitq::RotationType::Householder;

    rabitq::HNSWIndex idx(32, p);
    idx.build(cp.base.data(), 80, 1);
    rabitq::save_index(idx, path);
    const auto loaded = rabitq::load_index(path);
    std::remove(path.c_str());

    require(loaded.quantizer().bits() == 8, "8-bit reload mismatch");
    require(loaded.quantizer().rotation_type() == rabitq::RotationType::Householder, "HH mismatch");
    require(loaded.quantizer().ex_u7_codes() == idx.quantizer().ex_u7_codes(), "u7 mismatch");
    for (std::size_t i = 0; i < 5; ++i) {
        const auto a = idx.search(cp.queries.data() + i * 32, 10, 32, 0, true, true);
        const auto b = loaded.search(cp.queries.data() + i * 32, 10, 32, 0, true, true);
        require(a.size() == b.size(), "8-bit reload size mismatch");
        for (std::size_t j = 0; j < a.size(); ++j) {
            require(a[j].id == b[j].id, "8-bit reload id mismatch");
        }
    }
}

void test_non_multiple_64_end_to_end() {
    const std::string path = "/tmp/test_rabitq_v2_100d.rbtq";
    constexpr std::size_t n = 300;
    constexpr std::size_t dim = 100;
    const auto cp = make_clustered_pair(n, 20, dim, 6, 33);

    rabitq::HNSWParams p;
    p.m = 12;
    p.ef_construction = 80;
    p.ef_search = 80;
    p.seed = 33;
    p.bits = 4;
    p.rotation = rabitq::RotationType::FWHT;

    rabitq::HNSWIndex idx(dim, p);
    idx.build(cp.base.data(), n, 1);
    rabitq::save_index(idx, path);
    const auto loaded = rabitq::load_index(path);
    std::remove(path.c_str());

    double recall_norr = 0.0;
    double recall_rr = 0.0;
    for (std::size_t i = 0; i < 20; ++i) {
        const auto gt = brute_topk(cp.base.data(), n, dim, cp.queries.data() + i * dim, 10);
        recall_norr += compute_recall(gt, loaded.search(cp.queries.data() + i * dim, 10, 100, 0, true, true));
        recall_rr += compute_recall(gt, loaded.search(cp.queries.data() + i * dim, 10, 100, 100, true, true));
    }
    require(recall_norr / 20.0 > 0.80, "100D FWHT 4-bit no-rerank recall@10 too low");
    require(recall_rr / 20.0 > 0.95, "100D FWHT 4-bit rerank recall@10 too low");
}

void test_raw_stripped_index() {
    const std::string p_raw = "/tmp/test_rabitq_v2_raw.rbtq";
    const std::string p_noraw = "/tmp/test_rabitq_v2_noraw.rbtq";
    const auto cp = make_clustered_pair(200, 5, 128, 8, 66);

    rabitq::HNSWIndex with_raw(128, {12, 64, 48, 66, true, 4, rabitq::Metric::L2, rabitq::RotationType::FWHT});
    with_raw.build(cp.base.data(), 200, 1);
    rabitq::save_index(with_raw, p_raw);

    rabitq::HNSWIndex no_raw(128, {12, 64, 48, 66, false, 4, rabitq::Metric::L2, rabitq::RotationType::FWHT});
    no_raw.build(cp.base.data(), 200, 1);
    rabitq::save_index(no_raw, p_noraw);

    require(!no_raw.has_raw(), "raw-stripped index must not keep raw vectors");
    require(no_raw.index_bytes() < with_raw.index_bytes(), "raw-stripped must be smaller");

    const auto loaded = rabitq::load_index(p_noraw);
    std::remove(p_raw.c_str());
    std::remove(p_noraw.c_str());

    const auto res = loaded.search(cp.base.data(), 10, 48, 50, true, true);
    require(res.size() == 10, "raw-stripped search failed");
}

void test_fuzz_corrupted_index_checksum_and_truncate() {
    const std::string path = "/tmp/test_rabitq_v2_fuzz1.rbtq";
    const auto cp = make_clustered_pair(40, 2, 32, 3, 12);
    rabitq::HNSWIndex idx(32, {8, 32, 32, 12, true, 4, rabitq::Metric::L2, rabitq::RotationType::FWHT});
    idx.build(cp.base.data(), 40, 1);
    rabitq::save_index(idx, path);

    auto orig = read_bytes(path);

    auto flipped = orig;
    flipped[24] ^= static_cast<char>(0xFF);
    write_bytes(path, flipped);
    require(load_throws(path), "bit-flipped index must be rejected");

    auto trunc = orig;
    trunc.resize(40);
    write_bytes(path, trunc);
    require(load_throws(path), "truncated index must be rejected");

    auto trailing = orig;
    trailing.insert(trailing.end() - 8, 0x00);
    const std::uint64_t new_cs = fnv1a_bytes(trailing, trailing.size() - 8);
    std::memcpy(trailing.data() + trailing.size() - 8, &new_cs, sizeof(new_cs));
    write_bytes(path, trailing);
    require(load_throws(path), "trailing garbage index must be rejected");

    std::remove(path.c_str());
}

void test_fuzz_invalid_entry_point_and_huge_dim() {
    const std::string path = "/tmp/test_rabitq_v2_fuzz2.rbtq";
    const auto cp = make_clustered_pair(30, 2, 32, 3, 15);
    rabitq::HNSWIndex idx(32, {8, 32, 32, 15, false, 1, rabitq::Metric::L2, rabitq::RotationType::FWHT});
    idx.build(cp.base.data(), 30, 1);
    rabitq::save_index(idx, path);
    const auto orig = read_bytes(path);

    // Header layout: magic(4) ver(4) dim(8) padded(8) count(8) words(8) m(8) efc(8) efs(8) seed(8) max_l(4) ep(4) bits(1)...
    auto bad_ep = orig;
    const std::int32_t inv_ep = 9999;
    std::memcpy(bad_ep.data() + 76, &inv_ep, sizeof(inv_ep));
    std::uint64_t cs = fnv1a_bytes(bad_ep, bad_ep.size() - 8);
    std::memcpy(bad_ep.data() + bad_ep.size() - 8, &cs, sizeof(cs));
    write_bytes(path, bad_ep);
    require(load_throws(path), "out-of-bounds entry_point must be rejected");

    auto neg_ep = orig;
    const std::int32_t neg = -5;
    std::memcpy(neg_ep.data() + 76, &neg, sizeof(neg));
    cs = fnv1a_bytes(neg_ep, neg_ep.size() - 8);
    std::memcpy(neg_ep.data() + neg_ep.size() - 8, &cs, sizeof(cs));
    write_bytes(path, neg_ep);
    require(load_throws(path), "negative entry_point must be rejected");

    auto huge_dim = orig;
    const std::uint64_t d_huge = 1000000000ULL;
    std::memcpy(huge_dim.data() + 8, &d_huge, sizeof(d_huge));
    cs = fnv1a_bytes(huge_dim, huge_dim.size() - 8);
    std::memcpy(huge_dim.data() + huge_dim.size() - 8, &cs, sizeof(cs));
    write_bytes(path, huge_dim);
    require(load_throws(path), "huge dim=1e9 must be rejected without OOM");

    auto bad_bits = orig;
    bad_bits[80] = 3;
    cs = fnv1a_bytes(bad_bits, bad_bits.size() - 8);
    std::memcpy(bad_bits.data() + bad_bits.size() - 8, &cs, sizeof(cs));
    write_bytes(path, bad_bits);
    require(load_throws(path), "unsupported bits=3 must be rejected");

    std::remove(path.c_str());
}

void test_fuzz_bad_fbin_overflow() {
    const std::string path = "/tmp/test_rabitq_v2_bad.fbin";
    std::uint32_t hdr[2] = {1000000u, 1000000u};
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    out.close();

    bool threw = false;
    try {
        (void)rabitq::load_fbin(path);
    } catch (const std::exception&) {
        threw = true;
    }
    std::remove(path.c_str());
    require(threw, "overflowing fbin header must throw without OOM");
}

}

int main() {
    run_test("orthogonality_ptp_and_ppt", test_orthogonality_ptp_and_ppt);
    run_test("orthogonal_determinism", test_orthogonal_determinism);
    run_test("rotation_preserves_norm_and_dot", test_rotation_preserves_norm_and_dot);
    run_test("fwht_orthogonality_all_dims", test_fwht_orthogonality_all_dims);
    run_test("fwht_determinism", test_fwht_determinism);
    run_test("compression_ratios_all_bits", test_compression_ratios_all_bits);
    run_test("non_multiple_64_padding_zero", test_non_multiple_64_padding_zero);
    run_test("bitwise_popcount_exact_dot", test_bitwise_popcount_exact_dot);
    run_test("u7_pack_unpack_roundtrip", test_u7_pack_unpack_roundtrip);
    run_test("fastscan_avx2_equals_scalar_b124", test_fastscan_avx2_equals_scalar_b124);
    run_test("correction_factor_exact", test_correction_factor_exact);
    run_test("best_rescale_improves_cosine", test_best_rescale_improves_cosine);
    run_test("error_monotonicity_and_f_error_bound", test_error_monotonicity_and_f_error_bound);
    run_test("unbiased_estimator_float", test_unbiased_estimator_float);
    run_test("unbiased_estimator_4bit", test_unbiased_estimator_4bit);
    run_test("unbiased_l2_sq_estimator", test_unbiased_l2_sq_estimator);
    run_test("inner_product_metric_accuracy", test_inner_product_metric_accuracy);
    run_test("zero_norm_vector_edge_case", test_zero_norm_vector_edge_case);
    run_test("identical_vector_no_nan", test_identical_vector_no_nan);
    run_test("constant_rotated_query_safe", test_constant_rotated_query_safe);
    run_test("visited_list_wraparound", test_visited_list_wraparound);
    run_test("10k_ext_rabitq_4bit_no_rerank_and_2stage", test_10k_ext_rabitq_4bit_no_rerank_and_2stage);
    run_test("hnsw_recall_with_rerank", test_hnsw_recall_with_rerank);
    run_test("hnsw_results_sorted_and_unique", test_hnsw_results_sorted_and_unique);
    run_test("hnsw_batch_search_matches_single", test_hnsw_batch_search_matches_single);
    run_test("ivf_inner_product_and_batch", test_ivf_inner_product_and_batch);
    run_test("save_load_identical_fwht_4bit", test_save_load_identical_fwht_4bit);
    run_test("save_load_identical_householder_8bit", test_save_load_identical_householder_8bit);
    run_test("non_multiple_64_end_to_end", test_non_multiple_64_end_to_end);
    run_test("raw_stripped_index", test_raw_stripped_index);
    run_test("fuzz_corrupted_index_checksum_and_truncate", test_fuzz_corrupted_index_checksum_and_truncate);
    run_test("fuzz_invalid_entry_point_and_huge_dim", test_fuzz_invalid_entry_point_and_huge_dim);
    run_test("fuzz_bad_fbin_overflow", test_fuzz_bad_fbin_overflow);
    std::cout << "Passed " << g_passed << " tests.\n";
    return 0;
}
