#include "rabitq/ivf.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <thread>

namespace rabitq {

namespace {

struct MaxCmp {
    bool operator()(const SearchResult& a, const SearchResult& b) const noexcept {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.id < b.id;
    }
};

}

IVFRaBitQIndex::IVFRaBitQIndex(std::size_t dim, IVFParams params)
    : dim_(dim), params_(params),
      helper_(dim, params.seed, params.bits, params.metric, params.rotation) {
    if (dim == 0) {
        throw std::invalid_argument("dimension must be greater than zero");
    }
    if (params_.nlist == 0) {
        throw std::invalid_argument("nlist must be greater than zero");
    }
    padded_dim_ = helper_.padded_dim();
    words_ = helper_.words_per_vec();
}

void IVFRaBitQIndex::build(const float* data, std::size_t count, std::size_t num_threads) {
    count_ = count;
    centroids_.clear();
    rotated_centroids_.clear();
    lists_.clear();
    raw_data_.clear();
    if (count == 0) {
        return;
    }

    if (params_.keep_raw) {
        raw_data_.assign(data, data + count * dim_);
    }

    const std::size_t actual_nlist = std::min(params_.nlist, count);
    KMeansResult km = kmeans_pp(data, count, dim_, actual_nlist, params_.kmeans_iters, params_.seed);
    centroids_ = std::move(km.centroids);

    RotationTransform rot = make_rotation(dim_, params_.seed, params_.rotation);
    padded_dim_ = rot.out_dim;
    words_ = (padded_dim_ + 63) / 64;
    helper_ = RaBitQuantizer(dim_, params_.seed, params_.bits, params_.metric, rot.type);
    helper_.fit_with_centroid(std::vector<float>(dim_, 0.0f), std::move(rot));

    rotated_centroids_.resize(actual_nlist * padded_dim_, 0.0f);
    for (std::size_t c = 0; c < actual_nlist; ++c) {
        helper_.rotation().apply_forward(centroids_.data() + c * dim_,
                                          rotated_centroids_.data() + c * padded_dim_);
    }

    lists_.resize(actual_nlist);
    for (std::size_t i = 0; i < count; ++i) {
        lists_[km.assignments[i]].ids.push_back(static_cast<std::uint32_t>(i));
    }

    const std::size_t block_bytes = RaBitQuantizer::fastscan_bytes_per_plane(padded_dim_);
    const std::size_t ex_p = helper_.ex_planes_per_vec();
    const std::size_t u7b = helper_.u7_bytes_per_vec();

    auto build_cluster = [&](std::size_t c) {
        ClusterList& cl = lists_[c];
        const std::size_t m = cl.ids.size();
        if (m == 0) {
            return;
        }
        const std::size_t nblocks = (m + 31) / 32;
        cl.packed_sign.assign(nblocks * block_bytes, 0u);
        if (ex_p > 0) {
            cl.ex_planes.assign(m * ex_p * words_, 0ULL);
        }
        if (u7b > 0) {
            cl.ex_u7.assign(m * u7b, 0u);
        }
        cl.f_add.resize(m);
        cl.f_rescale_1.resize(m);
        cl.f_error_1.resize(m);
        cl.pop_b.resize(m);
        if (params_.bits > 1) {
            cl.f_rescale_ex.resize(m);
            cl.f_error_ex.resize(m);
            cl.sum_c.resize(m);
        }

        const float* centroid = centroids_.data() + c * dim_;
        const float* r_centroid = rotated_centroids_.data() + c * padded_dim_;
        std::vector<std::vector<std::uint64_t>> blk_signs(32);
        std::vector<const std::uint64_t*> blk_ptrs(32, nullptr);

        float max_r = 0.0f;
        for (std::size_t b = 0; b < nblocks; ++b) {
            const std::size_t start = b * 32;
            const std::size_t end = std::min(m, start + 32);
            const std::size_t valid = end - start;
            for (std::size_t v = 0; v < valid; ++v) {
                const std::size_t local = start + v;
                const std::uint32_t gid = cl.ids[local];
                EncodedVectorResult enc = helper_.encode_with_centroid(
                    data + static_cast<std::size_t>(gid) * dim_, centroid, r_centroid);
                blk_signs[v] = std::move(enc.sign_code);
                blk_ptrs[v] = blk_signs[v].data();

                if (ex_p > 0) {
                    std::memcpy(cl.ex_planes.data() + local * ex_p * words_,
                                enc.ex_planes.data(),
                                ex_p * words_ * sizeof(std::uint64_t));
                }
                if (u7b > 0) {
                    std::memcpy(cl.ex_u7.data() + local * u7b,
                                enc.ex_u7_packed.data(), u7b);
                }
                cl.f_add[local] = enc.f_add;
                cl.f_rescale_1[local] = enc.f_rescale_1;
                cl.f_error_1[local] = enc.f_error_1;
                cl.pop_b[local] = enc.pop_b;
                if (params_.bits > 1) {
                    cl.f_rescale_ex[local] = enc.f_rescale_ex;
                    cl.f_error_ex[local] = enc.f_error_ex;
                    cl.sum_c[local] = enc.sum_c;
                }
                if (enc.norm > max_r) {
                    max_r = enc.norm;
                }
            }
            RaBitQuantizer::pack_batch32_plane(blk_ptrs.data(), valid, padded_dim_,
                                               cl.packed_sign.data() + b * block_bytes);
        }
        cl.max_radius = max_r;
    };

    const std::size_t threads = (num_threads == 0)
                                    ? std::max<std::size_t>(1, std::thread::hardware_concurrency())
                                    : num_threads;
    if (threads <= 1 || actual_nlist < 4) {
        for (std::size_t c = 0; c < actual_nlist; ++c) {
            build_cluster(c);
        }
        return;
    }

    const std::size_t actual_threads = std::min(threads, actual_nlist);
    const std::size_t chunk = (actual_nlist + actual_threads - 1) / actual_threads;
    std::vector<std::jthread> pool;
    pool.reserve(actual_threads);
    for (std::size_t t = 0; t < actual_threads; ++t) {
        const std::size_t b = t * chunk;
        if (b >= actual_nlist) {
            break;
        }
        const std::size_t e = std::min(actual_nlist, b + chunk);
        pool.emplace_back([&, b, e]() {
            for (std::size_t c = b; c < e; ++c) {
                build_cluster(c);
            }
        });
    }
}

float IVFRaBitQIndex::eval_cluster_stage2_float(const ClusterList& cl, std::size_t local_idx,
                                                 const float* q_rot_res) const noexcept {
    const std::size_t block_idx = local_idx >> 5;
    const std::size_t lane = local_idx & 31;
    const std::size_t block_bytes = RaBitQuantizer::fastscan_bytes_per_plane(padded_dim_);
    const std::uint8_t* blk = cl.packed_sign.data() + block_idx * block_bytes;
    const std::size_t groups = (padded_dim_ + 3) / 4;

    if (params_.bits == 1) {
        double sum = 0.0;
        for (std::size_t g = 0; g < groups; ++g) {
            const std::uint8_t byte = blk[g * 16 + (lane & 15)];
            const std::uint8_t nib = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
            const std::size_t base = g * 4;
            for (std::size_t j = 0; j < 4 && base + j < padded_dim_; ++j) {
                const bool pos = ((nib >> j) & 1u) != 0u;
                const double qv = static_cast<double>(q_rot_res[base + j]);
                sum += pos ? qv : -qv;
            }
        }
        return static_cast<float>(sum);
    }

    if (params_.bits == 2) {
        const std::uint64_t* ep0 = cl.ex_planes.data() + local_idx * words_;
        double sum = 0.0;
        for (std::size_t g = 0; g < groups; ++g) {
            const std::uint8_t byte = blk[g * 16 + (lane & 15)];
            const std::uint8_t snib = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
            const std::size_t base = g * 4;
            const std::size_t w = base >> 6;
            const std::size_t sh = base & 63;
            const std::uint32_t lnib = static_cast<std::uint32_t>((ep0[w] >> sh) & 0x0FULL);
            for (std::size_t j = 0; j < 4 && base + j < padded_dim_; ++j) {
                const std::uint32_t s = (snib >> j) & 1u;
                const std::uint32_t l = (lnib >> j) & 1u;
                const float val = static_cast<float>(static_cast<int>((s << 1) | l)) - 1.5f;
                sum += static_cast<double>(val) * static_cast<double>(q_rot_res[base + j]);
            }
        }
        return static_cast<float>(sum);
    }

    if (params_.bits == 4) {
        const std::uint64_t* ep0 = cl.ex_planes.data() + local_idx * 3 * words_;
        const std::uint64_t* ep1 = ep0 + words_;
        const std::uint64_t* ep2 = ep1 + words_;
        double sum = 0.0;
        for (std::size_t g = 0; g < groups; ++g) {
            const std::uint8_t byte = blk[g * 16 + (lane & 15)];
            const std::uint8_t snib = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
            const std::size_t base = g * 4;
            const std::size_t w = base >> 6;
            const std::size_t sh = base & 63;
            const std::uint32_t n0 = static_cast<std::uint32_t>((ep0[w] >> sh) & 0x0FULL);
            const std::uint32_t n1 = static_cast<std::uint32_t>((ep1[w] >> sh) & 0x0FULL);
            const std::uint32_t n2 = static_cast<std::uint32_t>((ep2[w] >> sh) & 0x0FULL);
            for (std::size_t j = 0; j < 4 && base + j < padded_dim_; ++j) {
                const std::uint32_t c = ((n0 >> j) & 1u)
                                      | (((n1 >> j) & 1u) << 1)
                                      | (((n2 >> j) & 1u) << 2)
                                      | (((snib >> j) & 1u) << 3);
                const float val = static_cast<float>(static_cast<int>(c)) - 7.5f;
                sum += static_cast<double>(val) * static_cast<double>(q_rot_res[base + j]);
            }
        }
        return static_cast<float>(sum);
    }

    const std::size_t u7b = helper_.u7_bytes_per_vec();
    const std::uint8_t* packed = cl.ex_u7.data() + local_idx * u7b;
    const std::size_t groups8 = (padded_dim_ + 7) / 8;
    double sum = 0.0;
    for (std::size_t g8 = 0; g8 < groups8; ++g8) {
        const std::uint8_t* src = packed + g8 * 7;
        std::uint64_t acc = 0ULL;
        for (std::size_t b = 0; b < 7; ++b) {
            acc |= (static_cast<std::uint64_t>(src[b]) << (b * 8));
        }
        const std::size_t base = g8 * 8;
        for (std::size_t j = 0; j < 8 && base + j < padded_dim_; ++j) {
            const std::size_t coord = base + j;
            const std::size_t g4 = coord >> 2;
            const std::uint8_t byte = blk[g4 * 16 + (lane & 15)];
            const std::uint8_t nib = (lane < 16) ? (byte & 0x0Fu) : (byte >> 4);
            const bool pos = ((nib >> (coord & 3)) & 1u) != 0u;
            const float eh = static_cast<float>((acc >> (j * 7)) & 0x7Fu) + 0.5f;
            sum += static_cast<double>(pos ? eh : -eh) * static_cast<double>(q_rot_res[coord]);
        }
    }
    return static_cast<float>(sum);
}

std::vector<SearchResult> IVFRaBitQIndex::search(const float* query, std::size_t k,
                                                 std::size_t nprobe,
                                                 std::size_t rerank_k,
                                                 bool two_stage) const {
    if (count_ == 0 || lists_.empty() || k == 0) {
        return {};
    }

    const std::size_t nc = lists_.size();
    const std::size_t target_k = std::min(k, count_);
    const std::size_t cand_k = (rerank_k > 0 && has_raw())
                                   ? std::min(count_, std::max(rerank_k, target_k))
                                   : target_k;
    const std::size_t actual_probe = std::min(nc, nprobe > 0 ? nprobe : params_.nprobe);

    std::vector<std::pair<float, std::uint32_t>> order(nc);
    const float q_norm = l2_norm(query, dim_);
    for (std::size_t c = 0; c < nc; ++c) {
        const float* ctr = centroids_.data() + c * dim_;
        float score = 0.0f;
        if (params_.metric == Metric::InnerProduct) {
            score = -dot_product(query, ctr, dim_) - q_norm * lists_[c].max_radius;
        } else {
            score = l2_distance_sq(query, ctr, dim_);
        }
        order[c] = {score, static_cast<std::uint32_t>(c)};
    }
    std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(actual_probe),
                      order.end());

    std::vector<float> q_rot(padded_dim_);
    helper_.rotation().apply_forward(query, q_rot.data());

    std::priority_queue<SearchResult, std::vector<SearchResult>, MaxCmp> heap;
    const std::size_t block_bytes = RaBitQuantizer::fastscan_bytes_per_plane(padded_dim_);
    std::uint32_t dots[32];

    for (std::size_t pi = 0; pi < actual_probe; ++pi) {
        const std::size_t c = order[pi].second;
        const ClusterList& cl = lists_[c];
        const std::size_t m = cl.ids.size();
        if (m == 0) {
            continue;
        }

        const PreparedQuery pq = helper_.prepare_query_with_residual(
            query,
            centroids_.data() + c * dim_,
            q_rot.data(),
            rotated_centroids_.data() + c * padded_dim_,
            0,
            true);

        const std::size_t nblocks = (m + 31) / 32;
        for (std::size_t b = 0; b < nblocks; ++b) {
            const std::uint8_t* blk = cl.packed_sign.data() + b * block_bytes;
            RaBitQuantizer::fastscan_batch32(blk, pq.fastscan_lut.data(), padded_dim_, dots);
            const std::size_t start = b * 32;
            const std::size_t valid = std::min<std::size_t>(32, m - start);

            for (std::size_t v = 0; v < valid; ++v) {
                const std::size_t local = start + v;
                const float kth = (heap.size() < cand_k)
                                      ? std::numeric_limits<float>::infinity()
                                      : heap.top().distance;

                float dist = 0.0f;
                if (params_.bits == 1) {
                    const float ip_bar_q = pq.q_bias
                                         + pq.q_pop * static_cast<float>(cl.pop_b[local])
                                         + pq.q_dot * static_cast<float>(dots[v]);
                    dist = cl.f_add[local] + pq.q_add + cl.f_rescale_1[local] * ip_bar_q;
                } else if (two_stage) {
                    const float ip_bar_q = pq.q_bias
                                         + pq.q_pop * static_cast<float>(cl.pop_b[local])
                                         + pq.q_dot * static_cast<float>(dots[v]);
                    const float est1 = cl.f_add[local] + pq.q_add + cl.f_rescale_1[local] * ip_bar_q;
                    if (heap.size() >= cand_k && (est1 - cl.f_error_1[local] * pq.norm) >= kth) {
                        continue;
                    }
                    const float dot_ex = eval_cluster_stage2_float(cl, local, pq.rotated_res.data());
                    dist = cl.f_add[local] + pq.q_add + cl.f_rescale_ex[local] * dot_ex;
                } else {
                    const float dot_ex = eval_cluster_stage2_float(cl, local, pq.rotated_res.data());
                    dist = cl.f_add[local] + pq.q_add + cl.f_rescale_ex[local] * dot_ex;
                }

                if (params_.metric == Metric::L2 && dist < 0.0f) {
                    dist = 0.0f;
                }
                if (heap.size() < cand_k || dist < heap.top().distance) {
                    heap.push({cl.ids[local], dist});
                    if (heap.size() > cand_k) {
                        heap.pop();
                    }
                }
            }
        }
    }

    std::vector<SearchResult> results;
    results.reserve(heap.size());
    while (!heap.empty()) {
        results.push_back(heap.top());
        heap.pop();
    }

    if (rerank_k > 0 && has_raw()) {
        for (SearchResult& r : results) {
            r.distance = distance_by_metric(
                query, raw_data_.data() + static_cast<std::size_t>(r.id) * dim_, dim_, params_.metric);
        }
    }

    std::sort(results.begin(), results.end(),
              [](const SearchResult& a, const SearchResult& b) {
                  if (a.distance != b.distance) {
                      return a.distance < b.distance;
                  }
                  return a.id < b.id;
              });
    if (results.size() > target_k) {
        results.resize(target_k);
    }
    return results;
}

std::vector<std::vector<SearchResult>> IVFRaBitQIndex::search_batch(
    const float* queries, std::size_t nq, std::size_t k,
    std::size_t nprobe, std::size_t rerank_k, bool two_stage,
    std::size_t num_threads) const {
    std::vector<std::vector<SearchResult>> all(nq);
    if (nq == 0) {
        return all;
    }
    const std::size_t threads = (num_threads == 0)
                                    ? std::max<std::size_t>(1, std::thread::hardware_concurrency())
                                    : num_threads;
    if (threads <= 1 || nq < 16) {
        for (std::size_t i = 0; i < nq; ++i) {
            all[i] = search(queries + i * dim_, k, nprobe, rerank_k, two_stage);
        }
        return all;
    }

    const std::size_t actual_threads = std::min(threads, nq);
    const std::size_t chunk = (nq + actual_threads - 1) / actual_threads;
    std::vector<std::jthread> pool;
    pool.reserve(actual_threads);
    for (std::size_t t = 0; t < actual_threads; ++t) {
        const std::size_t b = t * chunk;
        if (b >= nq) {
            break;
        }
        const std::size_t e = std::min(nq, b + chunk);
        pool.emplace_back([&, b, e]() {
            for (std::size_t i = b; i < e; ++i) {
                all[i] = search(queries + i * dim_, k, nprobe, rerank_k, two_stage);
            }
        });
    }
    return all;
}

std::size_t IVFRaBitQIndex::code_bytes() const noexcept {
    std::size_t total = 0;
    for (const auto& cl : lists_) {
        total += cl.packed_sign.size() * sizeof(std::uint8_t);
        total += cl.ex_planes.size() * sizeof(std::uint64_t);
        total += cl.ex_u7.size() * sizeof(std::uint8_t);
    }
    return total;
}

std::size_t IVFRaBitQIndex::quantized_total_bytes() const noexcept {
    std::size_t total = code_bytes();
    for (const auto& cl : lists_) {
        total += (cl.f_add.size() + cl.f_rescale_1.size() + cl.f_error_1.size()) * sizeof(float);
        total += cl.pop_b.size() * sizeof(std::uint16_t);
        total += (cl.f_rescale_ex.size() + cl.f_error_ex.size()) * sizeof(float);
    }
    return total;
}

std::size_t IVFRaBitQIndex::index_bytes() const noexcept {
    std::size_t total = quantized_total_bytes();
    total += centroids_.size() * sizeof(float);
    total += rotated_centroids_.size() * sizeof(float);
    total += helper_.rotation().storage_bytes();
    for (const auto& cl : lists_) {
        total += cl.ids.size() * sizeof(std::uint32_t);
    }
    total += raw_data_.size() * sizeof(float);
    return total;
}

}
