#include "rabitq/hnsw.hpp"
#include "rabitq/linalg.hpp"
#include "rabitq/quantizer.hpp"
#include "rabitq/storage.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

bool is_fbin_path(const std::string& path) {
    return path.size() >= 5 && path.substr(path.size() - 5) == ".fbin";
}

rabitq::VectorDataset load_vectors_auto(const std::string& path) {
    return is_fbin_path(path) ? rabitq::load_fbin(path) : rabitq::load_csv_vectors(path);
}

std::vector<float> parse_inline_vec(const std::string& s) {
    std::vector<float> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) {
            out.push_back(std::stof(tok));
        }
    }
    return out;
}

std::vector<float> generate_clustered_data(std::size_t n, std::size_t dim,
                                           std::size_t clusters, std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> center_dist(0.0f, 3.0f);
    std::normal_distribution<float> noise_dist(0.0f, 1.0f);
    std::uniform_int_distribution<std::size_t> pick(0, clusters - 1);

    std::vector<float> centers(clusters * dim);
    for (float& v : centers) {
        v = center_dist(rng);
    }

    std::vector<float> data(n * dim);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t c = pick(rng);
        for (std::size_t d = 0; d < dim; ++d) {
            data[i * dim + d] = centers[c * dim + d] + noise_dist(rng);
        }
    }
    return data;
}

std::vector<std::uint32_t> exact_topk(const float* data, std::size_t n, std::size_t dim,
                                      const float* query, std::size_t k) {
    std::vector<rabitq::SearchResult> all(n);
    for (std::size_t i = 0; i < n; ++i) {
        all[i] = {static_cast<std::uint32_t>(i),
                  rabitq::l2_distance_sq(query, data + i * dim, dim)};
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

double recall_at_k(const std::vector<std::uint32_t>& truth,
                   const std::vector<rabitq::SearchResult>& pred) {
    std::unordered_set<std::uint32_t> gt(truth.begin(), truth.end());
    std::size_t hits = 0;
    for (const auto& r : pred) {
        if (gt.count(r.id)) {
            ++hits;
        }
    }
    return truth.empty() ? 1.0 : static_cast<double>(hits) / static_cast<double>(truth.size());
}

std::string get_opt(int argc, char** argv, const std::string& flag, const std::string& fallback) {
    for (int i = 2; i + 1 < argc; ++i) {
        if (argv[i] == flag) {
            return argv[i + 1];
        }
    }
    return fallback;
}

bool has_flag(int argc, char** argv, const std::string& flag) {
    for (int i = 2; i < argc; ++i) {
        if (argv[i] == flag) {
            return true;
        }
    }
    return false;
}

int cmd_bench(int argc, char** argv) {
    const std::size_t n = std::stoull(get_opt(argc, argv, "--n", "1500"));
    const std::size_t dim = std::stoull(get_opt(argc, argv, "--dim", "128"));
    const std::size_t nq = std::stoull(get_opt(argc, argv, "--queries", "100"));
    const std::size_t m = std::stoull(get_opt(argc, argv, "--m", "16"));
    const std::size_t efc = std::stoull(get_opt(argc, argv, "--efc", "100"));
    const std::size_t efs = std::stoull(get_opt(argc, argv, "--efs", "180"));
    const std::size_t rerank = std::stoull(get_opt(argc, argv, "--rerank", "180"));
    const std::uint64_t seed = std::stoull(get_opt(argc, argv, "--seed", "42"));
    const std::size_t k = 10;

    const std::vector<float> base = generate_clustered_data(n, dim, 16, seed);
    const std::vector<float> queries = generate_clustered_data(nq, dim, 16, seed + 1000);

    std::vector<std::vector<std::uint32_t>> truth(nq);
    for (std::size_t i = 0; i < nq; ++i) {
        truth[i] = exact_topk(base.data(), n, dim, queries.data() + i * dim, k);
    }

    rabitq::HNSWParams params;
    params.m = m;
    params.ef_construction = efc;
    params.ef_search = efs;
    params.seed = seed;
    params.keep_raw = true;

    rabitq::HNSWIndex index(dim, params);
    const auto t0 = std::chrono::steady_clock::now();
    index.build(base.data(), n);
    const auto t1 = std::chrono::steady_clock::now();
    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const auto& qz = index.quantizer();
    double ip_bias_4 = 0.0;
    double ip_sq_err_4 = 0.0;
    double ip_bias_f = 0.0;
    double ip_sq_err_f = 0.0;
    std::size_t pairs = 0;
    for (std::size_t qi = 0; qi < std::min<std::size_t>(nq, 20); ++qi) {
        const float* qvec = queries.data() + qi * dim;
        const auto pq = qz.prepare_query(qvec, seed + qi + 555, true);
        std::vector<float> qc(dim);
        for (std::size_t d = 0; d < dim; ++d) {
            qc[d] = qvec[d] - qz.centroid()[d];
        }
        const float qn = rabitq::l2_norm(qc.data(), dim);
        for (std::size_t oi = 0; oi < std::min<std::size_t>(n, 50); ++oi) {
            const float* ovec = base.data() + oi * dim;
            std::vector<float> oc(dim);
            for (std::size_t d = 0; d < dim; ++d) {
                oc[d] = ovec[d] - qz.centroid()[d];
            }
            const float on = rabitq::l2_norm(oc.data(), dim);
            if (on < 1e-8f || qn < 1e-8f) {
                continue;
            }
            const double exact_ip = rabitq::dot_product(oc.data(), qc.data(), dim) / (on * qn);
            const double est_4 = qz.estimate_inner_product_4bit(oi, pq);
            const double est_f = qz.estimate_inner_product_float(oi, pq);
            const double e4 = est_4 - exact_ip;
            const double ef = est_f - exact_ip;
            ip_bias_4 += e4;
            ip_sq_err_4 += e4 * e4;
            ip_bias_f += ef;
            ip_sq_err_f += ef * ef;
            ++pairs;
        }
    }

    const auto q0 = std::chrono::steady_clock::now();
    double rec_norr = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        auto res = index.search(queries.data() + i * dim, k, efs, 0, true);
        rec_norr += recall_at_k(truth[i], res);
    }
    const auto q1 = std::chrono::steady_clock::now();
    const double q_norr_s = std::chrono::duration<double>(q1 - q0).count();

    const auto r0 = std::chrono::steady_clock::now();
    double rec_rr = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        auto res = index.search(queries.data() + i * dim, k, efs, rerank, true);
        rec_rr += recall_at_k(truth[i], res);
    }
    const auto r1 = std::chrono::steady_clock::now();
    const double q_rr_s = std::chrono::duration<double>(r1 - r0).count();

    const double fp32_kb = static_cast<double>(n * dim * sizeof(float)) / 1024.0;
    const double code_kb = static_cast<double>(qz.code_bytes()) / 1024.0;
    const double qmeta_kb = static_cast<double>(qz.quantized_total_bytes()) / 1024.0;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "RaBitQ-HNSW benchmark\n";
    std::cout << "  dataset:             " << n << " x " << dim << "D (" << nq << " queries)\n";
    std::cout << "  hnsw params:         M=" << m << " efC=" << efc << " efS=" << efs
              << " rerank=" << rerank << "\n";
    std::cout << "  build time:          " << build_ms << " ms\n";
    std::cout << "  fp32 raw vectors:    " << fp32_kb << " KiB\n";
    std::cout << "  1-bit packed codes:  " << code_kb << " KiB ("
              << qz.compression_ratio_codes_only() << "x vs FP32)\n";
    std::cout << "  codes + factors:     " << qmeta_kb << " KiB ("
              << (fp32_kb / qmeta_kb) << "x vs FP32)\n";
    std::cout << "  ip bias (float q):   mean=" << (ip_bias_f / pairs)
              << " rmse=" << std::sqrt(ip_sq_err_f / pairs) << "\n";
    std::cout << "  ip bias (4-bit q):   mean=" << (ip_bias_4 / pairs)
              << " rmse=" << std::sqrt(ip_sq_err_4 / pairs) << "\n";
    std::cout << "  recall@" << k << " (no rerank): " << (rec_norr / nq)
              << "  qps=" << (nq / q_norr_s) << "\n";
    std::cout << "  recall@" << k << " (rerank " << rerank << "): " << (rec_rr / nq)
              << "  qps=" << (nq / q_rr_s) << "\n";
    return 0;
}

int cmd_index(int argc, char** argv) {
    const std::string input = get_opt(argc, argv, "--input", "");
    const std::string output = get_opt(argc, argv, "--output", "");
    if (input.empty() || output.empty()) {
        std::cerr << "usage: rabitq index --input <file.fbin|.csv> --output <index.rbtq> "
                  << "[--m 16] [--efc 100] [--seed 42] [--no-raw]\n";
        return 1;
    }

    const auto ds = load_vectors_auto(input);
    if (ds.count == 0 || ds.dim == 0) {
        std::cerr << "input dataset is empty\n";
        return 1;
    }

    rabitq::HNSWParams params;
    params.m = std::stoull(get_opt(argc, argv, "--m", "16"));
    params.ef_construction = std::stoull(get_opt(argc, argv, "--efc", "100"));
    params.seed = std::stoull(get_opt(argc, argv, "--seed", "42"));
    params.keep_raw = !has_flag(argc, argv, "--no-raw");

    rabitq::HNSWIndex index(ds.dim, params);
    index.build(ds.data.data(), ds.count);
    rabitq::save_index(index, output);

    std::cout << "saved index: " << output << " (" << ds.count << " x " << ds.dim
              << "D, code_ratio=" << std::fixed << std::setprecision(2)
              << index.quantizer().compression_ratio_codes_only() << "x)\n";
    return 0;
}

int cmd_search(int argc, char** argv) {
    const std::string index_path = get_opt(argc, argv, "--index", "");
    const std::string query_arg = get_opt(argc, argv, "--query", "");
    if (index_path.empty() || query_arg.empty()) {
        std::cerr << "usage: rabitq search --index <index.rbtq> --query <vec|file.csv|.fbin> "
                  << "[--k 10] [--efs 64] [--rerank 50]\n";
        return 1;
    }

    const std::size_t k = std::stoull(get_opt(argc, argv, "--k", "10"));
    const std::size_t efs = std::stoull(get_opt(argc, argv, "--efs", "64"));
    const std::size_t rerank = std::stoull(get_opt(argc, argv, "--rerank", "50"));

    const rabitq::HNSWIndex index = rabitq::load_index(index_path);
    std::vector<float> qvec;
    if (is_fbin_path(query_arg) || (query_arg.size() >= 4 && query_arg.substr(query_arg.size() - 4) == ".csv")) {
        const auto qds = load_vectors_auto(query_arg);
        if (qds.count == 0) {
            std::cerr << "empty query file\n";
            return 1;
        }
        qvec.assign(qds.data.begin(), qds.data.begin() + static_cast<std::ptrdiff_t>(qds.dim));
    } else {
        qvec = parse_inline_vec(query_arg);
    }

    if (qvec.size() != index.dim()) {
        std::cerr << "query dimension " << qvec.size() << " does not match index dimension "
                  << index.dim() << "\n";
        return 1;
    }

    const auto results = index.search(qvec.data(), k, efs, rerank, true);
    std::cout << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < results.size(); ++i) {
        std::cout << (i + 1) << "\tid=" << results[i].id << "\tdist_sq=" << results[i].distance << "\n";
    }
    return 0;
}

}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: rabitq <bench|index|search> [options]\n";
        return 1;
    }
    const std::string cmd = argv[1];
    try {
        if (cmd == "bench") {
            return cmd_bench(argc, argv);
        }
        if (cmd == "index") {
            return cmd_index(argc, argv);
        }
        if (cmd == "search") {
            return cmd_search(argc, argv);
        }
        std::cerr << "unknown command: " << cmd << "\n";
        return 1;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
