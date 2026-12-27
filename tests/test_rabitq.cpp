#include "rabitq/hnsw.hpp"
#include "rabitq/linalg.hpp"
#include "rabitq/quantizer.hpp"
#include "rabitq/storage.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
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

std::vector<float> make_clustered(std::size_t n, std::size_t dim, std::size_t clusters,
                                  std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> cdist(0.0f, 3.0f);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    std::uniform_int_distribution<std::size_t> pick(0, clusters - 1);

    std::vector<float> centers(clusters * dim);
    for (float& v : centers) {
        v = cdist(rng);
    }
    std::vector<float> data(n * dim);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t c = pick(rng);
        for (std::size_t d = 0; d < dim; ++d) {
            data[i * dim + d] = centers[c * dim + d] + ndist(rng);
        }
    }
    return data;
}

std::vector<std::uint32_t> brute_topk(const float* data, std::size_t n, std::size_t dim,
                                      const float* q, std::size_t k) {
    std::vector<rabitq::SearchResult> all(n);
    for (std::size_t i = 0; i < n; ++i) {
        all[i] = {static_cast<std::uint32_t>(i), rabitq::l2_distance_sq(q, data + i * dim, dim)};
    }
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k), all.end(),
                      [](const rabitq::SearchResult& a, const rabitq::SearchResult& b) {
                          return a.distance < b.distance;
                      });
    std::vector<std::uint32_t> ids(k);
    for (std::size_t i = 0; i < k; ++i) {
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

void test_compression_32x_ratio() {
    constexpr std::size_t dim = 128;
    constexpr std::size_t n = 200;
    const auto data = make_clustered(n, dim, 4, 11);
    rabitq::RaBitQuantizer q(dim, 42);
    q.fit(data.data(), n);
    q.encode_batch(data.data(), n);
    require(q.words_per_vec() == 2, "128D must use 2 uint64_t words");
    require(std::abs(q.compression_ratio_codes_only() - 32.0) < 1e-9,
            "code compression ratio must be exactly 32x");
}

void test_non_multiple_64_padding_zero() {
    for (std::size_t dim : {13u, 37u, 100u, 127u}) {
        const auto data = make_clustered(20, dim, 3, 21 + dim);
        rabitq::RaBitQuantizer q(dim, 55);
        q.fit(data.data(), 20);
        q.encode_batch(data.data(), 20);
        const std::size_t rem = dim & 63;
        const std::uint64_t tail_mask = ~((1ULL << rem) - 1ULL);
        for (std::size_t i = 0; i < 20; ++i) {
            const std::uint64_t last = q.code_ptr(i)[q.words_per_vec() - 1];
            require((last & tail_mask) == 0ULL, "unused padding bits in code must be zero");
        }
        const auto pq = q.prepare_query(data.data(), 99, true);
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

void test_correction_factor_exact() {
    constexpr std::size_t dim = 128;
    const auto data = make_clustered(10, dim, 2, 13);
    rabitq::RaBitQuantizer q(dim, 88);
    q.fit(data.data(), 10);
    q.encode_batch(data.data(), 10);

    std::vector<float> centered(dim), rotated(dim);
    const float inv_sqrt_d = q.inv_sqrt_d();
    for (std::size_t idx = 0; idx < 10; ++idx) {
        const float* v = data.data() + idx * dim;
        for (std::size_t d = 0; d < dim; ++d) {
            centered[d] = v[d] - q.centroid()[d];
        }
        const float n = rabitq::l2_norm(centered.data(), dim);
        for (float& x : centered) {
            x /= n;
        }
        q.rotation().apply_pt(centered.data(), rotated.data());

        double explicit_dot = 0.0;
        const std::uint64_t* code = q.code_ptr(idx);
        for (std::size_t d = 0; d < dim; ++d) {
            const bool b = ((code[d >> 6] >> (d & 63)) & 1ULL) != 0ULL;
            const double xbar = b ? inv_sqrt_d : -inv_sqrt_d;
            explicit_dot += xbar * static_cast<double>(rotated[d]);
        }
        require(std::abs(explicit_dot - q.o_bar_dot_o()[idx]) < 1e-5,
                "stored correction factor does not match explicit inner product");
    }
}

void test_unbiased_estimator_float() {
    constexpr std::size_t dim = 128;
    constexpr std::size_t pairs = 1000;
    std::mt19937_64 rng(31415);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    std::vector<float> objs(pairs * dim);
    std::vector<float> qs(pairs * dim);
    for (float& v : objs) {
        v = ndist(rng);
    }
    for (float& v : qs) {
        v = ndist(rng);
    }

    rabitq::RaBitQuantizer q(dim, 17);
    q.fit_with_centroid(std::vector<float>(dim, 0.0f), rabitq::make_orthogonal_matrix(dim, 17));
    q.encode_batch(objs.data(), pairs);

    double bias = 0.0;
    for (std::size_t i = 0; i < pairs; ++i) {
        const auto pq = q.prepare_query(qs.data() + i * dim, 1000 + i, true);
        const float* o = objs.data() + i * dim;
        const float* qv = qs.data() + i * dim;
        const double exact = rabitq::dot_product(o, qv, dim) /
                             (rabitq::l2_norm(o, dim) * rabitq::l2_norm(qv, dim));
        const double est = q.estimate_inner_product_float(i, pq);
        bias += (est - exact);
    }
    const double mean_bias = bias / static_cast<double>(pairs);
    require(std::abs(mean_bias) < 0.03, "float RaBitQ estimator mean bias exceeds 0.03");
}

void test_unbiased_estimator_4bit() {
    constexpr std::size_t dim = 128;
    constexpr std::size_t pairs = 1000;
    std::mt19937_64 rng(27182);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    std::vector<float> objs(pairs * dim);
    std::vector<float> qs(pairs * dim);
    for (float& v : objs) {
        v = ndist(rng);
    }
    for (float& v : qs) {
        v = ndist(rng);
    }

    rabitq::RaBitQuantizer q(dim, 29);
    q.fit_with_centroid(std::vector<float>(dim, 0.0f), rabitq::make_orthogonal_matrix(dim, 29));
    q.encode_batch(objs.data(), pairs);

    double bias = 0.0;
    for (std::size_t i = 0; i < pairs; ++i) {
        const auto pq = q.prepare_query(qs.data() + i * dim, 2000 + i, true);
        const float* o = objs.data() + i * dim;
        const float* qv = qs.data() + i * dim;
        const double exact = rabitq::dot_product(o, qv, dim) /
                             (rabitq::l2_norm(o, dim) * rabitq::l2_norm(qv, dim));
        const double est = q.estimate_inner_product_4bit(i, pq);
        bias += (est - exact);
    }
    const double mean_bias = bias / static_cast<double>(pairs);
    require(std::abs(mean_bias) < 0.03, "4-bit RaBitQ estimator mean bias exceeds 0.03");
}

void test_unbiased_l2_sq_estimator() {
    constexpr std::size_t dim = 128;
    constexpr std::size_t pairs = 1000;
    std::mt19937_64 rng(9999);
    std::normal_distribution<float> ndist(0.0f, 1.0f);

    std::vector<float> objs(pairs * dim);
    std::vector<float> qs(pairs * dim);
    for (float& v : objs) {
        v = ndist(rng);
    }
    for (float& v : qs) {
        v = ndist(rng);
    }

    rabitq::RaBitQuantizer q(dim, 61);
    q.fit_with_centroid(std::vector<float>(dim, 0.0f), rabitq::make_orthogonal_matrix(dim, 61));
    q.encode_batch(objs.data(), pairs);

    double bias = 0.0;
    double mean_exact = 0.0;
    for (std::size_t i = 0; i < pairs; ++i) {
        const auto pq = q.prepare_query(qs.data() + i * dim, 3000 + i, true);
        const double exact = rabitq::l2_distance_sq(objs.data() + i * dim, qs.data() + i * dim, dim);
        const double est = q.estimate_l2_sq_4bit(i, pq, false);
        bias += (est - exact);
        mean_exact += exact;
    }
    const double rel_bias = std::abs(bias) / mean_exact;
    require(rel_bias < 0.03, "L2 squared RaBitQ relative bias exceeds 3%");
}

void test_zero_norm_vector_edge_case() {
    constexpr std::size_t dim = 64;
    std::vector<float> centroid(dim, 1.0f);
    std::vector<float> other(dim, 1.0f);
    other[0] = 5.0f;

    rabitq::RaBitQuantizer q(dim, 5);
    q.fit_with_centroid(centroid, rabitq::make_orthogonal_matrix(dim, 5));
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
    rabitq::RaBitQuantizer q(dim, 19);
    q.fit_with_centroid(std::vector<float>(dim, 0.0f), rabitq::make_orthogonal_matrix(dim, 19));
    q.encode_one(v.data());
    const auto pq = q.prepare_query(v.data(), 11, true);
    const float df = q.estimate_l2_sq_float(0, pq, true);
    const float d4 = q.estimate_l2_sq_4bit(0, pq, true);
    require(std::isfinite(df) && std::isfinite(d4), "estimated distance must be finite");
    require(df >= 0.0f && d4 >= 0.0f, "clamped distance must be non-negative");
}

void test_constant_rotated_query_safe() {
    constexpr std::size_t dim = 64;
    const auto rot = rabitq::make_orthogonal_matrix(dim, 3);
    std::vector<float> target_rot(dim, 1.0f / std::sqrt(static_cast<float>(dim)));
    std::vector<float> qvec(dim);
    rot.apply_p(target_rot.data(), qvec.data());

    rabitq::RaBitQuantizer q(dim, 3);
    q.fit_with_centroid(std::vector<float>(dim, 0.0f), rot);
    q.encode_one(qvec.data());
    const auto pq = q.prepare_query(qvec.data(), 7, true);
    const float est = q.estimate_inner_product_4bit(0, pq);
    require(std::isfinite(est), "constant rotated query produced non-finite estimate");
}

void test_hnsw_recall_with_rerank() {
    constexpr std::size_t n = 1500;
    constexpr std::size_t dim = 128;
    constexpr std::size_t nq = 60;
    constexpr std::size_t k = 10;

    const auto base = make_clustered(n, dim, 16, 42);
    const auto queries = make_clustered(nq, dim, 16, 1042);

    rabitq::HNSWParams p;
    p.m = 16;
    p.ef_construction = 100;
    p.ef_search = 80;
    p.seed = 42;
    p.keep_raw = true;

    rabitq::HNSWIndex idx(dim, p);
    idx.build(base.data(), n);

    double total = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        const auto gt = brute_topk(base.data(), n, dim, queries.data() + i * dim, k);
        const auto res = idx.search(queries.data() + i * dim, k, 180, 180, true);
        total += compute_recall(gt, res);
    }
    const double mean_recall = total / static_cast<double>(nq);
    require(mean_recall > 0.90, "HNSW+RaBitQ+rerank recall@10 must exceed 0.90");
}

void test_hnsw_recall_without_rerank() {
    constexpr std::size_t n = 1000;
    constexpr std::size_t dim = 128;
    constexpr std::size_t nq = 50;
    constexpr std::size_t k = 10;

    const auto base = make_clustered(n, dim, 16, 77);
    const auto queries = make_clustered(nq, dim, 16, 1077);

    rabitq::HNSWParams p;
    p.m = 16;
    p.ef_construction = 100;
    p.ef_search = 80;
    p.seed = 77;
    p.keep_raw = true;

    rabitq::HNSWIndex idx(dim, p);
    idx.build(base.data(), n);

    double total_r10 = 0.0;
    double total_r100 = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        const auto gt10 = brute_topk(base.data(), n, dim, queries.data() + i * dim, k);
        const auto res100 = idx.search(queries.data() + i * dim, 100, 120, 0, true);
        std::vector<rabitq::SearchResult> top10(res100.begin(), res100.begin() + static_cast<std::ptrdiff_t>(k));
        total_r10 += compute_recall(gt10, top10);
        total_r100 += compute_recall(gt10, res100);
    }
    require(total_r10 / static_cast<double>(nq) > 0.15,
            "HNSW+RaBitQ (no rerank) recall@10 unexpectedly low");
    require(total_r100 / static_cast<double>(nq) > 0.80,
            "HNSW+RaBitQ (no rerank) candidate recall@100 too low");
}

void test_hnsw_results_sorted_and_unique() {
    const auto base = make_clustered(300, 64, 8, 9);
    rabitq::HNSWParams p;
    p.m = 12;
    p.ef_construction = 64;
    p.ef_search = 48;
    p.seed = 9;
    rabitq::HNSWIndex idx(64, p);
    idx.build(base.data(), 300);

    const auto res = idx.search(base.data(), 15, 48, 30, true);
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

void test_save_load_identical_search() {
    const std::string path = "/tmp/test_rabitq_roundtrip.rbtq";
    const auto base = make_clustered(250, 64, 6, 51);
    const auto queries = make_clustered(10, 64, 6, 551);

    rabitq::HNSWParams p;
    p.m = 12;
    p.ef_construction = 64;
    p.ef_search = 48;
    p.seed = 51;
    p.keep_raw = true;

    rabitq::HNSWIndex idx(64, p);
    idx.build(base.data(), 250);
    rabitq::save_index(idx, path);
    const auto loaded = rabitq::load_index(path);
    std::remove(path.c_str());

    require(loaded.dim() == idx.dim(), "dim mismatch after reload");
    require(loaded.size() == idx.size(), "size mismatch after reload");
    require(loaded.max_level() == idx.max_level(), "max_level mismatch");
    require(loaded.entry_point() == idx.entry_point(), "entry_point mismatch");
    require(loaded.quantizer().codes() == idx.quantizer().codes(), "codes mismatch");

    for (std::size_t i = 0; i < 10; ++i) {
        const auto a = idx.search(queries.data() + i * 64, 10, 48, 30, true);
        const auto b = loaded.search(queries.data() + i * 64, 10, 48, 30, true);
        require(a.size() == b.size(), "result size mismatch");
        for (std::size_t j = 0; j < a.size(); ++j) {
            require(a[j].id == b[j].id && a[j].distance == b[j].distance,
                    "reloaded index search output differs");
        }
    }
}

void test_corrupted_index_rejected() {
    const std::string path = "/tmp/test_rabitq_corrupt.rbtq";
    const auto base = make_clustered(40, 32, 3, 12);
    rabitq::HNSWIndex idx(32, {8, 32, 32, 12, true});
    idx.build(base.data(), 40);
    rabitq::save_index(idx, path);

    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(20);
    const char flip = static_cast<char>(0xFF);
    f.write(&flip, 1);
    f.close();

    bool threw = false;
    try {
        (void)rabitq::load_index(path);
    } catch (const std::exception&) {
        threw = true;
    }
    std::remove(path.c_str());
    require(threw, "corrupted index file must be rejected");
}

void test_non_multiple_64_end_to_end() {
    const std::string path = "/tmp/test_rabitq_100d.rbtq";
    constexpr std::size_t n = 300;
    constexpr std::size_t dim = 100;
    const auto base = make_clustered(n, dim, 6, 33);
    const auto queries = make_clustered(20, dim, 6, 1033);

    rabitq::HNSWIndex idx(dim, {12, 80, 64, 33, true});
    idx.build(base.data(), n);
    rabitq::save_index(idx, path);
    const auto loaded = rabitq::load_index(path);
    std::remove(path.c_str());

    double recall = 0.0;
    for (std::size_t i = 0; i < 20; ++i) {
        const auto gt = brute_topk(base.data(), n, dim, queries.data() + i * dim, 10);
        const auto res = loaded.search(queries.data() + i * dim, 10, 100, 100, true);
        recall += compute_recall(gt, res);
    }
    require(recall / 20.0 > 0.90, "100D end-to-end recall@10 too low");
}

void test_raw_stripped_index() {
    const std::string p_raw = "/tmp/test_rabitq_with_raw.rbtq";
    const std::string p_noraw = "/tmp/test_rabitq_no_raw.rbtq";
    const auto base = make_clustered(200, 128, 8, 66);

    rabitq::HNSWIndex with_raw(128, {12, 64, 48, 66, true});
    with_raw.build(base.data(), 200);
    rabitq::save_index(with_raw, p_raw);

    rabitq::HNSWIndex no_raw(128, {12, 64, 48, 66, false});
    no_raw.build(base.data(), 200);
    rabitq::save_index(no_raw, p_noraw);

    require(!no_raw.has_raw(), "raw-stripped index must not keep raw vectors");
    require(no_raw.index_bytes() < with_raw.index_bytes(),
            "raw-stripped index must occupy less memory");

    const auto loaded = rabitq::load_index(p_noraw);
    std::remove(p_raw.c_str());
    std::remove(p_noraw.c_str());

    const auto res = loaded.search(base.data(), 10, 48, 50, true);
    require(res.size() == 10, "raw-stripped search failed");
}

}

int main() {
    run_test("orthogonality_ptp_and_ppt", test_orthogonality_ptp_and_ppt);
    run_test("orthogonal_determinism", test_orthogonal_determinism);
    run_test("rotation_preserves_norm_and_dot", test_rotation_preserves_norm_and_dot);
    run_test("compression_32x_ratio", test_compression_32x_ratio);
    run_test("non_multiple_64_padding_zero", test_non_multiple_64_padding_zero);
    run_test("bitwise_popcount_exact_dot", test_bitwise_popcount_exact_dot);
    run_test("correction_factor_exact", test_correction_factor_exact);
    run_test("unbiased_estimator_float", test_unbiased_estimator_float);
    run_test("unbiased_estimator_4bit", test_unbiased_estimator_4bit);
    run_test("unbiased_l2_sq_estimator", test_unbiased_l2_sq_estimator);
    run_test("zero_norm_vector_edge_case", test_zero_norm_vector_edge_case);
    run_test("identical_vector_no_nan", test_identical_vector_no_nan);
    run_test("constant_rotated_query_safe", test_constant_rotated_query_safe);
    run_test("hnsw_recall_with_rerank", test_hnsw_recall_with_rerank);
    run_test("hnsw_recall_without_rerank", test_hnsw_recall_without_rerank);
    run_test("hnsw_results_sorted_and_unique", test_hnsw_results_sorted_and_unique);
    run_test("save_load_identical_search", test_save_load_identical_search);
    run_test("corrupted_index_rejected", test_corrupted_index_rejected);
    run_test("non_multiple_64_end_to_end", test_non_multiple_64_end_to_end);
    run_test("raw_stripped_index", test_raw_stripped_index);
    std::cout << "Passed " << g_passed << " tests.\n";
    return 0;
}
