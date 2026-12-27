#include "rabitq/hnsw.hpp"
#include "rabitq/ivf.hpp"
#include "rabitq/linalg.hpp"
#include "rabitq/quantizer.hpp"
#include "rabitq/storage.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <queue>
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

struct ClusteredDataset {
    std::vector<float> centers;
    std::vector<float> base;
    std::vector<float> queries;
};

ClusteredDataset generate_clustered_pair(std::size_t n, std::size_t nq,
                                         std::size_t dim, std::size_t clusters,
                                         std::uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> center_dist(0.0f, 3.0f);
    std::normal_distribution<float> noise_dist(0.0f, 1.0f);
    std::normal_distribution<float> q_noise_dist(0.0f, 0.85f);
    std::uniform_int_distribution<std::size_t> pick(0, clusters - 1);

    ClusteredDataset ds;
    ds.centers.resize(clusters * dim);
    for (float& v : ds.centers) {
        v = center_dist(rng);
    }

    ds.base.resize(n * dim);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t c = pick(rng);
        for (std::size_t d = 0; d < dim; ++d) {
            ds.base[i * dim + d] = ds.centers[c * dim + d] + noise_dist(rng);
        }
    }

    ds.queries.resize(nq * dim);
    for (std::size_t i = 0; i < nq; ++i) {
        const std::size_t c = pick(rng);
        for (std::size_t d = 0; d < dim; ++d) {
            ds.queries[i * dim + d] = ds.centers[c * dim + d] + q_noise_dist(rng);
        }
    }
    return ds;
}

std::vector<std::uint32_t> exact_topk(const float* data, std::size_t n, std::size_t dim,
                                      const float* query, std::size_t k, rabitq::Metric metric) {
    std::vector<rabitq::SearchResult> all(n);
    for (std::size_t i = 0; i < n; ++i) {
        all[i] = {static_cast<std::uint32_t>(i),
                  rabitq::distance_by_metric(query, data + i * dim, dim, metric)};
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

rabitq::Metric parse_metric(const std::string& s) {
    if (s == "ip" || s == "inner_product" || s == "cosine") {
        return rabitq::Metric::InnerProduct;
    }
    return rabitq::Metric::L2;
}

rabitq::RotationType parse_rotation(const std::string& s) {
    if (s == "householder" || s == "qr") {
        return rabitq::RotationType::Householder;
    }
    return rabitq::RotationType::FWHT;
}

double measure_ip_rmse(const rabitq::RaBitQuantizer& qz,
                       const float* base, std::size_t n,
                       const float* queries, std::size_t nq,
                       std::size_t dim, bool use_bbit_float) {
    double sq_err = 0.0;
    std::size_t pairs = 0;
    std::vector<float> qc(dim), oc(dim);
    const std::size_t lim_q = std::min<std::size_t>(nq, 25);
    const std::size_t lim_o = std::min<std::size_t>(n, 80);
    for (std::size_t qi = 0; qi < lim_q; ++qi) {
        const float* qvec = queries + qi * dim;
        const auto pq = qz.prepare_query(qvec, 0, true);
        for (std::size_t d = 0; d < dim; ++d) {
            qc[d] = qvec[d] - qz.centroid()[d];
        }
        const float qn = rabitq::l2_norm(qc.data(), dim);
        if (qn < 1e-8f) {
            continue;
        }
        for (std::size_t oi = 0; oi < lim_o; ++oi) {
            const float* ovec = base + oi * dim;
            for (std::size_t d = 0; d < dim; ++d) {
                oc[d] = ovec[d] - qz.centroid()[d];
            }
            const float on = rabitq::l2_norm(oc.data(), dim);
            if (on < 1e-8f) {
                continue;
            }
            const double exact_ip = rabitq::dot_product(oc.data(), qc.data(), dim) / (on * qn);
            const double est_ip = use_bbit_float
                                      ? qz.estimate_inner_product_bbit_float(oi, pq)
                                      : qz.estimate_inner_product_4bit(oi, pq);
            const double e = est_ip - exact_ip;
            sq_err += e * e;
            ++pairs;
        }
    }
    return pairs > 0 ? std::sqrt(sq_err / static_cast<double>(pairs)) : 0.0;
}

class SQ8HNSWBaseline {
public:
    SQ8HNSWBaseline(const rabitq::HNSWIndex& graph, const float* data, std::size_t n, std::size_t dim)
        : n_(n), dim_(dim), max_level_(graph.max_level()), entry_(graph.entry_point()),
          stride0_(graph.level0_stride()), l0_(graph.level0_links()), upper_(graph.upper_links()),
          mins_(dim, std::numeric_limits<float>::infinity()),
          scales_(dim, 1.0f),
          codes_(n * dim, 0u) {
        std::vector<float> maxs(dim, -std::numeric_limits<float>::infinity());
        for (std::size_t i = 0; i < n; ++i) {
            const float* row = data + i * dim;
            for (std::size_t d = 0; d < dim; ++d) {
                mins_[d] = std::min(mins_[d], row[d]);
                maxs[d] = std::max(maxs[d], row[d]);
            }
        }
        for (std::size_t d = 0; d < dim; ++d) {
            const float span = maxs[d] - mins_[d];
            scales_[d] = (span > 1e-12f) ? (span / 255.0f) : 0.0f;
        }
        for (std::size_t i = 0; i < n; ++i) {
            const float* row = data + i * dim;
            std::uint8_t* dst = codes_.data() + i * dim;
            for (std::size_t d = 0; d < dim; ++d) {
                if (scales_[d] == 0.0f) {
                    dst[d] = 0u;
                } else {
                    const float v = std::round((row[d] - mins_[d]) / scales_[d]);
                    dst[d] = static_cast<std::uint8_t>(std::clamp(v, 0.0f, 255.0f));
                }
            }
        }
    }

    float dist(const float* q, std::uint32_t id) const noexcept {
        const std::uint8_t* c = codes_.data() + static_cast<std::size_t>(id) * dim_;
        float acc = 0.0f;
        for (std::size_t d = 0; d < dim_; ++d) {
            const float rec = mins_[d] + scales_[d] * static_cast<float>(c[d]);
            const float diff = q[d] - rec;
            acc += diff * diff;
        }
        return acc;
    }

    std::vector<rabitq::SearchResult> search(const float* q, std::size_t k, std::size_t ef,
                                             rabitq::VisitedList& vl) const {
        auto nbs = [&](std::uint32_t node, int lvl, std::uint32_t& deg) -> const std::uint32_t* {
            if (lvl == 0) {
                const std::uint32_t* row = l0_.data() + static_cast<std::size_t>(node) * stride0_;
                deg = row[0];
                return row + 1;
            }
            const auto& v = upper_[node][static_cast<std::size_t>(lvl - 1)];
            deg = static_cast<std::uint32_t>(v.size());
            return v.data();
        };

        std::uint32_t curr = static_cast<std::uint32_t>(entry_);
        float curr_d = dist(q, curr);
        for (int lvl = max_level_; lvl > 0; --lvl) {
            bool imp = true;
            while (imp) {
                imp = false;
                std::uint32_t deg = 0;
                const std::uint32_t* p = nbs(curr, lvl, deg);
                for (std::uint32_t i = 0; i < deg; ++i) {
                    const float d = dist(q, p[i]);
                    if (d < curr_d) {
                        curr_d = d;
                        curr = p[i];
                        imp = true;
                    }
                }
            }
        }

        struct MinC {
            bool operator()(const rabitq::SearchResult& a, const rabitq::SearchResult& b) const noexcept {
                return a.distance > b.distance;
            }
        };
        struct MaxC {
            bool operator()(const rabitq::SearchResult& a, const rabitq::SearchResult& b) const noexcept {
                return a.distance < b.distance;
            }
        };

        vl.reset();
        vl.mark(curr);
        std::priority_queue<rabitq::SearchResult, std::vector<rabitq::SearchResult>, MinC> cands;
        std::priority_queue<rabitq::SearchResult, std::vector<rabitq::SearchResult>, MaxC> res;
        cands.push({curr, curr_d});
        res.push({curr, curr_d});
        while (!cands.empty()) {
            const auto top = cands.top();
            cands.pop();
            if (top.distance > res.top().distance && res.size() >= ef) {
                break;
            }
            std::uint32_t deg = 0;
            const std::uint32_t* p = nbs(top.id, 0, deg);
            for (std::uint32_t i = 0; i < deg; ++i) {
                const std::uint32_t nb = p[i];
                if (vl.visited(nb)) {
                    continue;
                }
                vl.mark(nb);
                const float d = dist(q, nb);
                if (res.size() < ef || d < res.top().distance) {
                    cands.push({nb, d});
                    res.push({nb, d});
                    if (res.size() > ef) {
                        res.pop();
                    }
                }
            }
        }
        std::vector<rabitq::SearchResult> out;
        out.reserve(res.size());
        while (!res.empty()) {
            out.push_back(res.top());
            res.pop();
        }
        std::reverse(out.begin(), out.end());
        if (out.size() > k) {
            out.resize(k);
        }
        return out;
    }

    double rmse_ip(const float* data, const float* queries, std::size_t nq,
                   const std::vector<float>& centroid) const {
        double sq = 0.0;
        std::size_t pairs = 0;
        std::vector<float> oc(dim_), qc(dim_), rc(dim_);
        const std::size_t lq = std::min<std::size_t>(nq, 25);
        const std::size_t lo = std::min<std::size_t>(n_, 80);
        for (std::size_t qi = 0; qi < lq; ++qi) {
            const float* q = queries + qi * dim_;
            for (std::size_t d = 0; d < dim_; ++d) qc[d] = q[d] - centroid[d];
            const float qn = rabitq::l2_norm(qc.data(), dim_);
            if (qn < 1e-8f) continue;
            for (std::size_t oi = 0; oi < lo; ++oi) {
                const float* o = data + oi * dim_;
                const std::uint8_t* c = codes_.data() + oi * dim_;
                for (std::size_t d = 0; d < dim_; ++d) {
                    oc[d] = o[d] - centroid[d];
                    rc[d] = (mins_[d] + scales_[d] * static_cast<float>(c[d])) - centroid[d];
                }
                const float on = rabitq::l2_norm(oc.data(), dim_);
                const float rn = rabitq::l2_norm(rc.data(), dim_);
                if (on < 1e-8f || rn < 1e-8f) continue;
                const double exact = rabitq::dot_product(oc.data(), qc.data(), dim_) / (on * qn);
                const double est = rabitq::dot_product(rc.data(), qc.data(), dim_) / (rn * qn);
                const double e = est - exact;
                sq += e * e;
                ++pairs;
            }
        }
        return pairs > 0 ? std::sqrt(sq / static_cast<double>(pairs)) : 0.0;
    }

    std::size_t payload_bytes() const noexcept {
        return codes_.size() + (mins_.size() + scales_.size()) * sizeof(float);
    }

private:
    std::size_t n_;
    std::size_t dim_;
    int max_level_;
    std::int32_t entry_;
    std::size_t stride0_;
    const std::vector<std::uint32_t>& l0_;
    const std::vector<std::vector<std::vector<std::uint32_t>>>& upper_;
    std::vector<float> mins_;
    std::vector<float> scales_;
    std::vector<std::uint8_t> codes_;
};

struct ParetoRow {
    std::string method;
    double recall10 = 0.0;
    double qps = 0.0;
    double ram_mib = 0.0;
    double ratio = 0.0;
    double rmse = 0.0;
};

int cmd_pareto(int argc, char** argv) {
    const std::size_t n = std::stoull(get_opt(argc, argv, "--n", "10000"));
    const std::size_t dim = std::stoull(get_opt(argc, argv, "--dim", "128"));
    const std::size_t nq = std::stoull(get_opt(argc, argv, "--queries", "200"));
    const std::size_t m = std::stoull(get_opt(argc, argv, "--m", "16"));
    const std::size_t efc = std::stoull(get_opt(argc, argv, "--efc", "120"));
    const std::size_t efs = std::stoull(get_opt(argc, argv, "--efs", "128"));
    const std::uint64_t seed = std::stoull(get_opt(argc, argv, "--seed", "42"));
    const std::size_t k = 10;

    const auto ds = generate_clustered_pair(n, nq, dim, 32, seed);
    std::vector<std::vector<std::uint32_t>> truth(nq);
    for (std::size_t i = 0; i < nq; ++i) {
        truth[i] = exact_topk(ds.base.data(), n, dim, ds.queries.data() + i * dim, k, rabitq::Metric::L2);
    }

    const double fp32_bytes = static_cast<double>(n * dim * sizeof(float));
    std::vector<ParetoRow> rows;

    // 1. FP32-HNSW baseline (reuses the same HNSW graph structure with exact L2).
    rabitq::HNSWParams base_p;
    base_p.m = m;
    base_p.ef_construction = efc;
    base_p.ef_search = efs;
    base_p.seed = seed;
    base_p.keep_raw = true;
    base_p.bits = 1;
    base_p.rotation = rabitq::RotationType::FWHT;
    rabitq::HNSWIndex idx1(dim, base_p);
    idx1.build(ds.base.data(), n, 0);

    {
        rabitq::VisitedList vl(n);
        const auto& l0 = idx1.level0_links();
        const auto& up = idx1.upper_links();
        const std::size_t stride0 = idx1.level0_stride();
        const int max_l = idx1.max_level();
        const std::int32_t ep = idx1.entry_point();
        auto nbs = [&](std::uint32_t node, int lvl, std::uint32_t& deg) -> const std::uint32_t* {
            if (lvl == 0) {
                const std::uint32_t* row = l0.data() + static_cast<std::size_t>(node) * stride0;
                deg = row[0];
                return row + 1;
            }
            const auto& v = up[node][static_cast<std::size_t>(lvl - 1)];
            deg = static_cast<std::uint32_t>(v.size());
            return v.data();
        };

        auto t0 = std::chrono::steady_clock::now();
        double rec = 0.0;
        for (std::size_t qi = 0; qi < nq; ++qi) {
            const float* q = ds.queries.data() + qi * dim;
            std::uint32_t curr = static_cast<std::uint32_t>(ep);
            float curr_d = rabitq::l2_distance_sq(q, ds.base.data() + static_cast<std::size_t>(curr) * dim, dim);
            for (int lvl = max_l; lvl > 0; --lvl) {
                bool imp = true;
                while (imp) {
                    imp = false;
                    std::uint32_t deg = 0;
                    const std::uint32_t* p = nbs(curr, lvl, deg);
                    for (std::uint32_t i = 0; i < deg; ++i) {
                        const float d = rabitq::l2_distance_sq(q, ds.base.data() + static_cast<std::size_t>(p[i]) * dim, dim);
                        if (d < curr_d) {
                            curr_d = d;
                            curr = p[i];
                            imp = true;
                        }
                    }
                }
            }
            struct MinC {
                bool operator()(const rabitq::SearchResult& a, const rabitq::SearchResult& b) const noexcept {
                    return a.distance > b.distance;
                }
            };
            struct MaxC {
                bool operator()(const rabitq::SearchResult& a, const rabitq::SearchResult& b) const noexcept {
                    return a.distance < b.distance;
                }
            };
            vl.reset();
            vl.mark(curr);
            std::priority_queue<rabitq::SearchResult, std::vector<rabitq::SearchResult>, MinC> cands;
            std::priority_queue<rabitq::SearchResult, std::vector<rabitq::SearchResult>, MaxC> res;
            cands.push({curr, curr_d});
            res.push({curr, curr_d});
            while (!cands.empty()) {
                const auto top = cands.top();
                cands.pop();
                if (top.distance > res.top().distance && res.size() >= efs) break;
                std::uint32_t deg = 0;
                const std::uint32_t* p = nbs(top.id, 0, deg);
                for (std::uint32_t i = 0; i < deg; ++i) {
                    const std::uint32_t nb = p[i];
                    if (vl.visited(nb)) continue;
                    vl.mark(nb);
                    const float d = rabitq::l2_distance_sq(q, ds.base.data() + static_cast<std::size_t>(nb) * dim, dim);
                    if (res.size() < efs || d < res.top().distance) {
                        cands.push({nb, d});
                        res.push({nb, d});
                        if (res.size() > efs) res.pop();
                    }
                }
            }
            std::vector<rabitq::SearchResult> out;
            out.reserve(res.size());
            while (!res.empty()) {
                out.push_back(res.top());
                res.pop();
            }
            std::reverse(out.begin(), out.end());
            if (out.size() > k) out.resize(k);
            rec += recall_at_k(truth[qi], out);
        }
        auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double total_b = fp32_bytes + static_cast<double>(idx1.graph_bytes());
        rows.push_back({"FP32-HNSW", rec / nq, nq / sec, total_b / (1024.0 * 1024.0), 1.0, 0.0});
    }

    // 2. SQ8-HNSW baseline
    {
        SQ8HNSWBaseline sq8(idx1, ds.base.data(), n, dim);
        rabitq::VisitedList vl(n);
        auto t0 = std::chrono::steady_clock::now();
        double rec = 0.0;
        for (std::size_t qi = 0; qi < nq; ++qi) {
            auto out = sq8.search(ds.queries.data() + qi * dim, k, efs, vl);
            rec += recall_at_k(truth[qi], out);
        }
        auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double total_b = static_cast<double>(sq8.payload_bytes() + idx1.graph_bytes());
        const double rmse = sq8.rmse_ip(ds.base.data(), ds.queries.data(), nq, idx1.quantizer().centroid());
        rows.push_back({"SQ8-HNSW", rec / nq, nq / sec, total_b / (1024.0 * 1024.0),
                        fp32_bytes / static_cast<double>(sq8.payload_bytes()), rmse});
    }

    // 3. Naive BQ (sign without rotation or correction factor, Hamming ranking)
    {
        const std::size_t words = (dim + 63) / 64;
        const auto ctr = idx1.quantizer().centroid();
        std::vector<std::uint64_t> codes(n * words, 0ULL);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t d = 0; d < dim; ++d) {
                if (ds.base[i * dim + d] >= ctr[d]) {
                    codes[i * words + (d >> 6)] |= (1ULL << (d & 63));
                }
            }
        }
        auto t0 = std::chrono::steady_clock::now();
        double rec = 0.0;
        std::vector<std::uint64_t> qcode(words, 0ULL);
        std::vector<rabitq::SearchResult> all(n);
        for (std::size_t qi = 0; qi < nq; ++qi) {
            std::fill(qcode.begin(), qcode.end(), 0ULL);
            const float* q = ds.queries.data() + qi * dim;
            for (std::size_t d = 0; d < dim; ++d) {
                if (q[d] >= ctr[d]) {
                    qcode[d >> 6] |= (1ULL << (d & 63));
                }
            }
            for (std::size_t i = 0; i < n; ++i) {
                std::size_t ham = 0;
                const std::uint64_t* c = codes.data() + i * words;
                for (std::size_t w = 0; w < words; ++w) {
                    ham += static_cast<std::size_t>(std::popcount(c[w] ^ qcode[w]));
                }
                all[i] = {static_cast<std::uint32_t>(i), static_cast<float>(ham)};
            }
            std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k), all.end(),
                              [](const rabitq::SearchResult& a, const rabitq::SearchResult& b) {
                                  return a.distance < b.distance;
                              });
            std::vector<rabitq::SearchResult> top(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k));
            rec += recall_at_k(truth[qi], top);
        }
        auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        double sq = 0.0;
        std::size_t pairs = 0;
        for (std::size_t qi = 0; qi < std::min<std::size_t>(nq, 25); ++qi) {
            const float* q = ds.queries.data() + qi * dim;
            std::vector<float> qc(dim);
            for (std::size_t d = 0; d < dim; ++d) qc[d] = q[d] - ctr[d];
            const float qn = rabitq::l2_norm(qc.data(), dim);
            for (std::size_t oi = 0; oi < std::min<std::size_t>(n, 80); ++oi) {
                const float* o = ds.base.data() + oi * dim;
                std::vector<float> oc(dim);
                for (std::size_t d = 0; d < dim; ++d) oc[d] = o[d] - ctr[d];
                const float on = rabitq::l2_norm(oc.data(), dim);
                if (on < 1e-8f || qn < 1e-8f) continue;
                const double exact = rabitq::dot_product(oc.data(), qc.data(), dim) / (on * qn);
                std::size_t ham = 0;
                for (std::size_t d = 0; d < dim; ++d) {
                    const bool bo = o[d] >= ctr[d];
                    const bool bq = q[d] >= ctr[d];
                    if (bo != bq) ++ham;
                }
                const double est = 1.0 - 2.0 * static_cast<double>(ham) / static_cast<double>(dim);
                const double e = est - exact;
                sq += e * e;
                ++pairs;
            }
        }
        const double code_b = static_cast<double>(codes.size() * sizeof(std::uint64_t));
        rows.push_back({"BQ-naive", rec / nq, nq / sec, code_b / (1024.0 * 1024.0),
                        fp32_bytes / code_b, std::sqrt(sq / std::max<std::size_t>(1, pairs))});
    }

    auto bench_hnsw = [&](const std::string& label, std::size_t bits, bool two_stage, std::size_t rerank) {
        rabitq::HNSWParams p = base_p;
        p.bits = bits;
        p.keep_raw = (rerank > 0);
        rabitq::HNSWIndex idx(dim, p);
        idx.build(ds.base.data(), n, 0);
        const auto t0 = std::chrono::steady_clock::now();
        double rec = 0.0;
        for (std::size_t qi = 0; qi < nq; ++qi) {
            auto out = idx.search(ds.queries.data() + qi * dim, k, efs, rerank, true, two_stage);
            rec += recall_at_k(truth[qi], out);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double rmse = measure_ip_rmse(idx.quantizer(), ds.base.data(), n,
                                            ds.queries.data(), nq, dim, bits > 1);
        const double ram_b = static_cast<double>(idx.quantizer().quantized_total_bytes() + idx.graph_bytes()
                             + idx.quantizer().centroid().size() * sizeof(float)
                             + idx.quantizer().rotation().storage_bytes());
        rows.push_back({label, rec / nq, nq / sec, ram_b / (1024.0 * 1024.0),
                        idx.quantizer().compression_ratio_total(), rmse});
    };

    bench_hnsw("RaBitQ-1bit (no rerank)", 1, false, 0);
    bench_hnsw("ExtRaBitQ-2bit (no rerank)", 2, false, 0);
    bench_hnsw("ExtRaBitQ-2bit (2-stage)", 2, true, 0);
    bench_hnsw("ExtRaBitQ-4bit (no rerank)", 4, false, 0);
    bench_hnsw("ExtRaBitQ-4bit (2-stage)", 4, true, 0);

    auto bench_ivf = [&](const std::string& label, std::size_t bits, std::size_t nprobe, bool two_stage) {
        rabitq::IVFParams ip;
        ip.nlist = 64;
        ip.nprobe = nprobe;
        ip.kmeans_iters = 15;
        ip.bits = bits;
        ip.metric = rabitq::Metric::L2;
        ip.rotation = rabitq::RotationType::FWHT;
        ip.seed = seed;
        ip.keep_raw = false;
        rabitq::IVFRaBitQIndex ivf(dim, ip);
        ivf.build(ds.base.data(), n, 0);
        const auto t0 = std::chrono::steady_clock::now();
        double rec = 0.0;
        for (std::size_t qi = 0; qi < nq; ++qi) {
            auto out = ivf.search(ds.queries.data() + qi * dim, k, nprobe, 0, two_stage);
            rec += recall_at_k(truth[qi], out);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double qbytes = static_cast<double>(ivf.quantized_total_bytes());
        const double total_b = static_cast<double>(ivf.index_bytes());
        rabitq::RaBitQuantizer tmp(dim, seed, bits, rabitq::Metric::L2, rabitq::RotationType::FWHT);
        tmp.fit(ds.base.data(), n);
        tmp.encode_batch(ds.base.data(), std::min<std::size_t>(n, 100), 1);
        const double rmse = measure_ip_rmse(tmp, ds.base.data(), std::min<std::size_t>(n, 100),
                                            ds.queries.data(), nq, dim, bits > 1);
        rows.push_back({label, rec / nq, nq / sec, total_b / (1024.0 * 1024.0),
                        fp32_bytes / qbytes, rmse});
    };

    bench_ivf("IVF-RaBitQ-4bit (no rerank)", 4, 16, false);
    bench_ivf("IVF-RaBitQ-4bit (2-stage)", 4, 16, true);
    bench_ivf("IVF-RaBitQ-8bit (2-stage)", 8, 16, true);

    std::cout << "Pareto Benchmark: N=" << n << " x " << dim << "D, queries=" << nq
              << ", k=" << k << ", M=" << m << ", efC=" << efc << ", efS=" << efs
              << ", FP32=" << std::fixed << std::setprecision(2)
              << (fp32_bytes / (1024.0 * 1024.0)) << " MiB\n\n";
    std::cout << "| Method | Recall@10 | QPS | RAM (MiB) | Compression | RMSE |\n";
    std::cout << "| :--- | ---: | ---: | ---: | ---: | ---: |\n";
    for (const auto& r : rows) {
        std::cout << "| " << r.method
                  << " | " << std::fixed << std::setprecision(4) << r.recall10
                  << " | " << std::fixed << std::setprecision(1) << r.qps
                  << " | " << std::fixed << std::setprecision(2) << r.ram_mib
                  << " | " << std::fixed << std::setprecision(2) << r.ratio << "x"
                  << " | " << std::fixed << std::setprecision(4) << r.rmse
                  << " |\n";
    }
    return 0;
}

int cmd_bench(int argc, char** argv) {
    if (has_flag(argc, argv, "--pareto")) {
        return cmd_pareto(argc, argv);
    }

    const std::size_t n = std::stoull(get_opt(argc, argv, "--n", "1500"));
    const std::size_t dim = std::stoull(get_opt(argc, argv, "--dim", "128"));
    const std::size_t nq = std::stoull(get_opt(argc, argv, "--queries", "100"));
    const std::size_t m = std::stoull(get_opt(argc, argv, "--m", "16"));
    const std::size_t efc = std::stoull(get_opt(argc, argv, "--efc", "100"));
    const std::size_t efs = std::stoull(get_opt(argc, argv, "--efs", "180"));
    const std::size_t rerank = std::stoull(get_opt(argc, argv, "--rerank", "180"));
    const std::size_t bits = std::stoull(get_opt(argc, argv, "--bits", "4"));
    const std::uint64_t seed = std::stoull(get_opt(argc, argv, "--seed", "42"));
    const rabitq::Metric metric = parse_metric(get_opt(argc, argv, "--metric", "l2"));
    const rabitq::RotationType rot = parse_rotation(get_opt(argc, argv, "--rotation", "fwht"));
    const bool use_ivf = has_flag(argc, argv, "--ivf");
    const std::size_t k = 10;

    const auto ds = generate_clustered_pair(n, nq, dim, 16, seed);
    std::vector<std::vector<std::uint32_t>> truth(nq);
    for (std::size_t i = 0; i < nq; ++i) {
        truth[i] = exact_topk(ds.base.data(), n, dim, ds.queries.data() + i * dim, k, metric);
    }

    if (use_ivf) {
        rabitq::IVFParams ip;
        ip.nlist = std::stoull(get_opt(argc, argv, "--nlist", "32"));
        ip.nprobe = std::stoull(get_opt(argc, argv, "--nprobe", "8"));
        ip.bits = bits;
        ip.metric = metric;
        ip.rotation = rot;
        ip.seed = seed;
        ip.keep_raw = (rerank > 0);
        rabitq::IVFRaBitQIndex ivf(dim, ip);
        const auto t0 = std::chrono::steady_clock::now();
        ivf.build(ds.base.data(), n, 0);
        const auto t1 = std::chrono::steady_clock::now();

        const auto q0 = std::chrono::steady_clock::now();
        double rec_norr = 0.0;
        for (std::size_t i = 0; i < nq; ++i) {
            auto res = ivf.search(ds.queries.data() + i * dim, k, ip.nprobe, 0, true);
            rec_norr += recall_at_k(truth[i], res);
        }
        const auto q1 = std::chrono::steady_clock::now();
        const double q_s = std::chrono::duration<double>(q1 - q0).count();
        const double fp32_kb = static_cast<double>(n * dim * sizeof(float)) / 1024.0;
        const double qmeta_kb = static_cast<double>(ivf.quantized_total_bytes()) / 1024.0;
        std::cout << std::fixed << std::setprecision(4);
        std::cout << "IVF-RaBitQ benchmark (" << bits << "-bit, "
                  << (rot == rabitq::RotationType::FWHT ? "FWHT" : "Householder") << ")\n";
        std::cout << "  dataset:             " << n << " x " << dim << "D (" << nq << " queries)\n";
        std::cout << "  build time:          "
                  << std::chrono::duration<double, std::milli>(t1 - t0).count() << " ms\n";
        std::cout << "  codes + factors:     " << qmeta_kb << " KiB (" << (fp32_kb / qmeta_kb) << "x vs FP32)\n";
        std::cout << "  recall@" << k << " (2-stage):  " << (rec_norr / nq)
                  << "  qps=" << (nq / q_s) << "\n";
        return 0;
    }

    rabitq::HNSWParams params;
    params.m = m;
    params.ef_construction = efc;
    params.ef_search = efs;
    params.seed = seed;
    params.keep_raw = true;
    params.bits = bits;
    params.metric = metric;
    params.rotation = rot;

    rabitq::HNSWIndex index(dim, params);
    const auto t0 = std::chrono::steady_clock::now();
    index.build(ds.base.data(), n, 0);
    const auto t1 = std::chrono::steady_clock::now();
    const double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const auto& qz = index.quantizer();
    const double rmse1 = measure_ip_rmse(qz, ds.base.data(), n, ds.queries.data(), nq, dim, false);
    const double rmseb = measure_ip_rmse(qz, ds.base.data(), n, ds.queries.data(), nq, dim, true);

    const auto q0 = std::chrono::steady_clock::now();
    double rec_norr = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        auto res = index.search(ds.queries.data() + i * dim, k, efs, 0, true, true);
        rec_norr += recall_at_k(truth[i], res);
    }
    const auto q1 = std::chrono::steady_clock::now();
    const double q_norr_s = std::chrono::duration<double>(q1 - q0).count();

    const auto r0 = std::chrono::steady_clock::now();
    double rec_rr = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
        auto res = index.search(ds.queries.data() + i * dim, k, efs, rerank, true, true);
        rec_rr += recall_at_k(truth[i], res);
    }
    const auto r1 = std::chrono::steady_clock::now();
    const double q_rr_s = std::chrono::duration<double>(r1 - r0).count();

    const double fp32_kb = static_cast<double>(n * dim * sizeof(float)) / 1024.0;
    const double code_kb = static_cast<double>(qz.code_bytes()) / 1024.0;
    const double qmeta_kb = static_cast<double>(qz.quantized_total_bytes()) / 1024.0;

    std::cout << std::fixed << std::setprecision(4);
    std::cout << "RaBitQ-HNSW v2 benchmark (" << bits << "-bit, "
              << (rot == rabitq::RotationType::FWHT ? "FWHT" : "Householder") << ")\n";
    std::cout << "  dataset:             " << n << " x " << dim << "D (" << nq << " queries)\n";
    std::cout << "  hnsw params:         M=" << m << " efC=" << efc << " efS=" << efs
              << " rerank=" << rerank << "\n";
    std::cout << "  build time:          " << build_ms << " ms\n";
    std::cout << "  fp32 raw vectors:    " << fp32_kb << " KiB\n";
    std::cout << "  packed codes:        " << code_kb << " KiB ("
              << qz.compression_ratio_codes_only() << "x vs FP32)\n";
    std::cout << "  codes + factors:     " << qmeta_kb << " KiB ("
              << (fp32_kb / qmeta_kb) << "x vs FP32)\n";
    std::cout << "  ip rmse (stage 1):   " << rmse1 << "\n";
    std::cout << "  ip rmse (" << bits << "-bit):     " << rmseb << "\n";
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
                  << "[--m 16] [--efc 100] [--bits 4] [--metric l2|ip] "
                  << "[--rotation fwht|householder] [--seed 42] [--no-raw]\n";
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
    params.bits = std::stoull(get_opt(argc, argv, "--bits", "4"));
    params.metric = parse_metric(get_opt(argc, argv, "--metric", "l2"));
    params.rotation = parse_rotation(get_opt(argc, argv, "--rotation", "fwht"));
    params.seed = std::stoull(get_opt(argc, argv, "--seed", "42"));
    params.keep_raw = !has_flag(argc, argv, "--no-raw");

    rabitq::HNSWIndex index(ds.dim, params);
    index.build(ds.data.data(), ds.count, 0);
    rabitq::save_index(index, output);

    std::cout << "saved index: " << output << " (" << ds.count << " x " << ds.dim
              << "D, " << params.bits << "-bit, code_ratio=" << std::fixed << std::setprecision(2)
              << index.quantizer().compression_ratio_codes_only() << "x)\n";
    return 0;
}

int cmd_search(int argc, char** argv) {
    const std::string index_path = get_opt(argc, argv, "--index", "");
    const std::string query_arg = get_opt(argc, argv, "--query", "");
    if (index_path.empty() || query_arg.empty()) {
        std::cerr << "usage: rabitq search --index <index.rbtq> --query <vec|file.csv|.fbin> "
                  << "[--k 10] [--efs 64] [--rerank 50] [--no-two-stage]\n";
        return 1;
    }

    const std::size_t k = std::stoull(get_opt(argc, argv, "--k", "10"));
    const std::size_t efs = std::stoull(get_opt(argc, argv, "--efs", "64"));
    const std::size_t rerank = std::stoull(get_opt(argc, argv, "--rerank", "50"));
    const bool two_stage = !has_flag(argc, argv, "--no-two-stage");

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

    const auto results = index.search(qvec.data(), k, efs, rerank, true, two_stage);
    std::cout << std::fixed << std::setprecision(6);
    for (std::size_t i = 0; i < results.size(); ++i) {
        std::cout << (i + 1) << "\tid=" << results[i].id << "\tdist=" << results[i].distance << "\n";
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
