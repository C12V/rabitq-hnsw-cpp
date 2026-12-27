#include "rabitq/hnsw.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>
#include <stdexcept>
#include <thread>

namespace rabitq {

namespace {

std::uint64_t next_u64(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

struct MinCmp {
    bool operator()(const SearchResult& a, const SearchResult& b) const noexcept {
        if (a.distance != b.distance) {
            return a.distance > b.distance;
        }
        return a.id > b.id;
    }
};

struct MaxCmp {
    bool operator()(const SearchResult& a, const SearchResult& b) const noexcept {
        if (a.distance != b.distance) {
            return a.distance < b.distance;
        }
        return a.id < b.id;
    }
};

struct VisitedGuard {
    VisitedListPool& pool;
    std::unique_ptr<VisitedList> vl;

    VisitedGuard(VisitedListPool& p) : pool(p), vl(p.acquire()) {}
    ~VisitedGuard() { pool.release(std::move(vl)); }
};

}

HNSWIndex::HNSWIndex(std::size_t dim, HNSWParams params)
    : dim_(dim),
      params_(params),
      quantizer_(dim, params.seed, params.bits, params.metric, params.rotation),
      visited_pool_(std::make_unique<VisitedListPool>(0)) {
    if (dim == 0) {
        throw std::invalid_argument("dimension must be greater than zero");
    }
    if (params_.m < 2) {
        throw std::invalid_argument("HNSW parameter M must be at least 2");
    }
    level_mult_ = 1.0 / std::log(static_cast<double>(params_.m));
}

int HNSWIndex::sample_level(std::uint64_t& rng_state) const noexcept {
    double u = static_cast<double>(next_u64(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    if (u < 1e-15) {
        u = 1e-15;
    }
    return static_cast<int>(-std::log(u) * level_mult_);
}

std::size_t HNSWIndex::max_links(int level) const noexcept {
    return (level == 0) ? max_m0() : params_.m;
}

float HNSWIndex::node_distance(std::uint32_t a, std::uint32_t b,
                               const float* build_raw) const noexcept {
    return distance_by_metric(build_raw + static_cast<std::size_t>(a) * dim_,
                              build_raw + static_cast<std::size_t>(b) * dim_,
                              dim_, params_.metric);
}

float HNSWIndex::query_node_distance(const PreparedQuery& pq, std::uint32_t node,
                                     bool use_4bit, bool two_stage, float kth_dist) const noexcept {
    if (!use_4bit) {
        if (quantizer_.bits() > 1) {
            return quantizer_.estimate_distance_stage2(node, pq, true);
        }
        return (params_.metric == Metric::InnerProduct)
                   ? quantizer_.estimate_distance_stage2(node, pq, true)
                   : quantizer_.estimate_l2_sq_float(node, pq, true);
    }
    if (two_stage && quantizer_.bits() > 1) {
        return quantizer_.estimate_distance_2stage(node, pq, kth_dist, true);
    }
    if (!two_stage && quantizer_.bits() > 1) {
        return quantizer_.estimate_distance_stage2(node, pq, true);
    }
    return quantizer_.estimate_distance_stage1(node, pq, true);
}

void HNSWIndex::set_neighbors(std::uint32_t node, int level,
                              const std::vector<std::uint32_t>& nbs) noexcept {
    if (level == 0) {
        std::uint32_t* row = level0_links_.data() + static_cast<std::size_t>(node) * level0_stride();
        const std::size_t cap = std::min(nbs.size(), max_m0());
        row[0] = static_cast<std::uint32_t>(cap);
        for (std::size_t i = 0; i < cap; ++i) {
            row[1 + i] = nbs[i];
        }
        return;
    }
    upper_links_[node][static_cast<std::size_t>(level - 1)] = nbs;
}

std::uint32_t HNSWIndex::greedy_descend_build(const float* q_raw,
                                              std::uint32_t curr, int from_level, int to_level,
                                              const float* build_raw) const noexcept {
    float curr_dist = distance_by_metric(q_raw, build_raw + static_cast<std::size_t>(curr) * dim_,
                                         dim_, params_.metric);
    for (int lvl = from_level; lvl > to_level; --lvl) {
        bool improved = true;
        while (improved) {
            improved = false;
            std::uint32_t deg = 0;
            const std::uint32_t* nbs = neighbor_ptr(curr, lvl, deg);
            for (std::uint32_t i = 0; i < deg; ++i) {
                const std::uint32_t nb = nbs[i];
                const float d = distance_by_metric(
                    q_raw, build_raw + static_cast<std::size_t>(nb) * dim_, dim_, params_.metric);
                if (d < curr_dist) {
                    curr_dist = d;
                    curr = nb;
                    improved = true;
                }
            }
        }
    }
    return curr;
}

std::uint32_t HNSWIndex::greedy_descend_query(const PreparedQuery& pq, std::uint32_t curr,
                                              int from_level, int to_level,
                                              bool use_4bit) const noexcept {
    const float inf = std::numeric_limits<float>::infinity();
    float curr_dist = query_node_distance(pq, curr, use_4bit, false, inf);
    for (int lvl = from_level; lvl > to_level; --lvl) {
        bool improved = true;
        while (improved) {
            improved = false;
            std::uint32_t deg = 0;
            const std::uint32_t* nbs = neighbor_ptr(curr, lvl, deg);
            for (std::uint32_t i = 0; i < deg; ++i) {
                const std::uint32_t nb = nbs[i];
                if (i + 1 < deg) {
                    __builtin_prefetch(quantizer_.code_ptr(nbs[i + 1]), 0, 1);
                }
                const float d = query_node_distance(pq, nb, use_4bit, false, inf);
                if (d < curr_dist) {
                    curr_dist = d;
                    curr = nb;
                    improved = true;
                }
            }
        }
    }
    return curr;
}

std::vector<SearchResult> HNSWIndex::search_layer_build(const float* q_raw,
                                                        std::uint32_t entry,
                                                        std::size_t ef,
                                                        int level,
                                                        const float* build_raw,
                                                        VisitedList& vl) const {
    vl.mark(entry);
    const float entry_dist = distance_by_metric(
        q_raw, build_raw + static_cast<std::size_t>(entry) * dim_, dim_, params_.metric);
    std::priority_queue<SearchResult, std::vector<SearchResult>, MinCmp> candidates;
    std::priority_queue<SearchResult, std::vector<SearchResult>, MaxCmp> results;
    candidates.push({entry, entry_dist});
    results.push({entry, entry_dist});

    while (!candidates.empty()) {
        const SearchResult curr = candidates.top();
        candidates.pop();
        if (curr.distance > results.top().distance && results.size() >= ef) {
            break;
        }
        std::uint32_t deg = 0;
        const std::uint32_t* nbs = neighbor_ptr(curr.id, level, deg);
        for (std::uint32_t i = 0; i < deg; ++i) {
            const std::uint32_t nb = nbs[i];
            if (i + 1 < deg) {
                __builtin_prefetch(build_raw + static_cast<std::size_t>(nbs[i + 1]) * dim_, 0, 1);
            }
            if (vl.visited(nb)) {
                continue;
            }
            vl.mark(nb);
            const float d = distance_by_metric(
                q_raw, build_raw + static_cast<std::size_t>(nb) * dim_, dim_, params_.metric);
            if (results.size() < ef || d < results.top().distance) {
                candidates.push({nb, d});
                results.push({nb, d});
                if (results.size() > ef) {
                    results.pop();
                }
            }
        }
    }

    std::vector<SearchResult> out;
    out.reserve(results.size());
    while (!results.empty()) {
        out.push_back(results.top());
        results.pop();
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::vector<SearchResult> HNSWIndex::search_layer_query(const PreparedQuery& pq,
                                                        std::uint32_t entry,
                                                        std::size_t ef,
                                                        int level,
                                                        bool use_4bit,
                                                        bool two_stage,
                                                        VisitedList& vl) const {
    vl.mark(entry);
    const float inf = std::numeric_limits<float>::infinity();
    const float entry_dist = query_node_distance(pq, entry, use_4bit, two_stage, inf);
    std::priority_queue<SearchResult, std::vector<SearchResult>, MinCmp> candidates;
    std::priority_queue<SearchResult, std::vector<SearchResult>, MaxCmp> results;
    candidates.push({entry, entry_dist});
    results.push({entry, entry_dist});

    while (!candidates.empty()) {
        const SearchResult curr = candidates.top();
        candidates.pop();
        if (curr.distance > results.top().distance && results.size() >= ef) {
            break;
        }
        std::uint32_t deg = 0;
        const std::uint32_t* nbs = neighbor_ptr(curr.id, level, deg);
        for (std::uint32_t i = 0; i < deg; ++i) {
            const std::uint32_t nb = nbs[i];
            if (i + 1 < deg) {
                __builtin_prefetch(quantizer_.code_ptr(nbs[i + 1]), 0, 1);
            }
            if (vl.visited(nb)) {
                continue;
            }
            vl.mark(nb);
            const float kth = (results.size() < ef) ? inf : results.top().distance;
            const float d = query_node_distance(pq, nb, use_4bit, two_stage, kth);
            if (results.size() < ef || d < results.top().distance) {
                candidates.push({nb, d});
                results.push({nb, d});
                if (results.size() > ef) {
                    results.pop();
                }
            }
        }
    }

    std::vector<SearchResult> out;
    out.reserve(results.size());
    while (!results.empty()) {
        out.push_back(results.top());
        results.pop();
    }
    std::reverse(out.begin(), out.end());
    return out;
}

std::vector<std::uint32_t> HNSWIndex::select_neighbors_heuristic(
    std::uint32_t base_id,
    std::vector<SearchResult> candidates,
    std::size_t limit,
    const float* build_raw) const {
    std::sort(candidates.begin(), candidates.end(),
              [](const SearchResult& a, const SearchResult& b) {
                  if (a.distance != b.distance) {
                      return a.distance < b.distance;
                  }
                  return a.id < b.id;
              });

    std::vector<std::uint32_t> selected;
    std::vector<std::uint32_t> discarded;
    selected.reserve(limit);
    discarded.reserve(candidates.size());

    for (const SearchResult& cand : candidates) {
        if (cand.id == base_id) {
            continue;
        }
        if (selected.size() >= limit) {
            break;
        }
        bool keep = true;
        for (std::uint32_t prev : selected) {
            if (node_distance(cand.id, prev, build_raw) < cand.distance) {
                keep = false;
                break;
            }
        }
        if (keep) {
            selected.push_back(cand.id);
        } else {
            discarded.push_back(cand.id);
        }
    }

    for (std::uint32_t id : discarded) {
        if (selected.size() >= limit) {
            break;
        }
        selected.push_back(id);
    }
    return selected;
}

void HNSWIndex::build(const float* data, std::size_t count, std::size_t num_threads) {
    if (dim_ == 0) {
        throw std::logic_error("index dimension is not initialized");
    }
    levels_.clear();
    level0_links_.clear();
    upper_links_.clear();
    raw_data_.clear();
    max_level_ = -1;
    entry_point_ = -1;

    const std::size_t threads = (num_threads == 0)
                                    ? std::max<std::size_t>(1, std::thread::hardware_concurrency())
                                    : num_threads;

    quantizer_ = RaBitQuantizer(dim_, params_.seed, params_.bits, params_.metric, params_.rotation);
    quantizer_.fit(data, count);
    quantizer_.encode_batch(data, count, threads);

    if (!visited_pool_) {
        visited_pool_ = std::make_unique<VisitedListPool>(count);
    } else {
        visited_pool_->reset_capacity(count);
    }

    if (count == 0) {
        return;
    }

    if (params_.keep_raw) {
        raw_data_.assign(data, data + count * dim_);
    }

    levels_.resize(count, 0);
    level0_links_.assign(count * level0_stride(), 0u);
    upper_links_.resize(count);

    std::uint64_t rng = params_.seed ^ 0x517cc1b727220a95ULL;
    for (std::size_t i = 0; i < count; ++i) {
        const int lvl = sample_level(rng);
        levels_[i] = lvl;
        if (lvl > 0) {
            upper_links_[i].resize(static_cast<std::size_t>(lvl));
        }
    }

    auto insert_sequential = [&](std::size_t begin, std::size_t end) {
        VisitedGuard guard(*visited_pool_);
        for (std::size_t i = begin; i < end; ++i) {
            const std::uint32_t id = static_cast<std::uint32_t>(i);
            const int lvl = levels_[i];
            if (entry_point_ < 0) {
                entry_point_ = static_cast<std::int32_t>(id);
                max_level_ = lvl;
                continue;
            }
            const float* vec = data + i * dim_;
            std::uint32_t curr = static_cast<std::uint32_t>(entry_point_);
            if (max_level_ > lvl) {
                curr = greedy_descend_build(vec, curr, max_level_, lvl, data);
            }
            const int top = std::min(lvl, max_level_);
            for (int lc = top; lc >= 0; --lc) {
                guard.vl->reset();
                auto found = search_layer_build(vec, curr, params_.ef_construction, lc, data, *guard.vl);
                const std::size_t limit = max_links(lc);
                auto neighbors = select_neighbors_heuristic(id, found, limit, data);
                set_neighbors(id, lc, neighbors);

                for (std::uint32_t nb : neighbors) {
                    std::uint32_t deg = 0;
                    const std::uint32_t* cur_nbs = neighbor_ptr(nb, lc, deg);
                    std::vector<std::uint32_t> merged(cur_nbs, cur_nbs + deg);
                    merged.push_back(id);
                    if (merged.size() > limit) {
                        std::vector<SearchResult> nb_cands;
                        nb_cands.reserve(merged.size());
                        for (std::uint32_t x : merged) {
                            nb_cands.push_back({x, node_distance(nb, x, data)});
                        }
                        merged = select_neighbors_heuristic(nb, std::move(nb_cands), limit, data);
                    }
                    set_neighbors(nb, lc, merged);
                }

                if (!found.empty()) {
                    curr = found.front().id;
                }
            }
            if (lvl > max_level_) {
                max_level_ = lvl;
                entry_point_ = static_cast<std::int32_t>(id);
            }
        }
    };

    if (threads <= 1 || count < 256) {
        insert_sequential(0, count);
        return;
    }

    const std::size_t seed_prefix = std::min<std::size_t>(count, 64);
    insert_sequential(0, seed_prefix);

    std::vector<std::mutex> node_locks(count);
    std::mutex global_mu;
    const std::size_t remaining = count - seed_prefix;
    const std::size_t actual_threads = std::min(threads, remaining);
    const std::size_t chunk = (remaining + actual_threads - 1) / actual_threads;

    auto insert_worker = [&](std::size_t begin, std::size_t end) {
        VisitedGuard guard(*visited_pool_);
        for (std::size_t i = begin; i < end; ++i) {
            const std::uint32_t id = static_cast<std::uint32_t>(i);
            const int lvl = levels_[i];
            const float* vec = data + i * dim_;

            std::uint32_t curr = 0;
            int cur_max = 0;
            {
                std::lock_guard<std::mutex> gl(global_mu);
                curr = static_cast<std::uint32_t>(entry_point_);
                cur_max = max_level_;
            }

            if (cur_max > lvl) {
                float curr_dist = distance_by_metric(
                    vec, data + static_cast<std::size_t>(curr) * dim_, dim_, params_.metric);
                for (int l = cur_max; l > lvl; --l) {
                    bool improved = true;
                    while (improved) {
                        improved = false;
                        std::vector<std::uint32_t> nbs_copy;
                        {
                            std::lock_guard<std::mutex> nl(node_locks[curr]);
                            std::uint32_t deg = 0;
                            const std::uint32_t* p = neighbor_ptr(curr, l, deg);
                            nbs_copy.assign(p, p + deg);
                        }
                        for (std::uint32_t nb : nbs_copy) {
                            const float d = distance_by_metric(
                                vec, data + static_cast<std::size_t>(nb) * dim_, dim_, params_.metric);
                            if (d < curr_dist) {
                                curr_dist = d;
                                curr = nb;
                                improved = true;
                            }
                        }
                    }
                }
            }

            const int top = std::min(lvl, cur_max);
            for (int lc = top; lc >= 0; --lc) {
                guard.vl->reset();
                guard.vl->mark(curr);
                const float entry_dist = distance_by_metric(
                    vec, data + static_cast<std::size_t>(curr) * dim_, dim_, params_.metric);
                std::priority_queue<SearchResult, std::vector<SearchResult>, MinCmp> cands;
                std::priority_queue<SearchResult, std::vector<SearchResult>, MaxCmp> res;
                cands.push({curr, entry_dist});
                res.push({curr, entry_dist});
                std::vector<std::uint32_t> nbs_copy;
                while (!cands.empty()) {
                    const SearchResult top_c = cands.top();
                    cands.pop();
                    if (top_c.distance > res.top().distance && res.size() >= params_.ef_construction) {
                        break;
                    }
                    {
                        std::lock_guard<std::mutex> nl(node_locks[top_c.id]);
                        std::uint32_t deg = 0;
                        const std::uint32_t* p = neighbor_ptr(top_c.id, lc, deg);
                        nbs_copy.assign(p, p + deg);
                    }
                    for (std::uint32_t nb : nbs_copy) {
                        if (guard.vl->visited(nb)) {
                            continue;
                        }
                        guard.vl->mark(nb);
                        const float d = distance_by_metric(
                            vec, data + static_cast<std::size_t>(nb) * dim_, dim_, params_.metric);
                        if (res.size() < params_.ef_construction || d < res.top().distance) {
                            cands.push({nb, d});
                            res.push({nb, d});
                            if (res.size() > params_.ef_construction) {
                                res.pop();
                            }
                        }
                    }
                }
                std::vector<SearchResult> found;
                found.reserve(res.size());
                while (!res.empty()) {
                    found.push_back(res.top());
                    res.pop();
                }
                std::reverse(found.begin(), found.end());

                const std::size_t limit = max_links(lc);
                auto neighbors = select_neighbors_heuristic(id, found, limit, data);
                {
                    std::lock_guard<std::mutex> nl(node_locks[id]);
                    set_neighbors(id, lc, neighbors);
                }

                for (std::uint32_t nb : neighbors) {
                    std::lock_guard<std::mutex> nl(node_locks[nb]);
                    std::uint32_t deg = 0;
                    const std::uint32_t* cur_nbs = neighbor_ptr(nb, lc, deg);
                    std::vector<std::uint32_t> merged(cur_nbs, cur_nbs + deg);
                    merged.push_back(id);
                    if (merged.size() > limit) {
                        std::vector<SearchResult> nb_cands;
                        nb_cands.reserve(merged.size());
                        for (std::uint32_t x : merged) {
                            nb_cands.push_back({x, node_distance(nb, x, data)});
                        }
                        merged = select_neighbors_heuristic(nb, std::move(nb_cands), limit, data);
                    }
                    set_neighbors(nb, lc, merged);
                }

                if (!found.empty()) {
                    curr = found.front().id;
                }
            }

            if (lvl > cur_max) {
                std::lock_guard<std::mutex> gl(global_mu);
                if (lvl > max_level_) {
                    max_level_ = lvl;
                    entry_point_ = static_cast<std::int32_t>(id);
                }
            }
        }
    };

    std::vector<std::jthread> pool;
    pool.reserve(actual_threads);
    for (std::size_t t = 0; t < actual_threads; ++t) {
        const std::size_t b = seed_prefix + t * chunk;
        if (b >= count) {
            break;
        }
        const std::size_t e = std::min(count, b + chunk);
        pool.emplace_back(insert_worker, b, e);
    }
}

std::vector<SearchResult> HNSWIndex::search(const float* query, std::size_t k,
                                            std::size_t ef_search,
                                            std::size_t rerank_k,
                                            bool use_4bit,
                                            bool two_stage) const {
    if (levels_.empty() || entry_point_ < 0 || k == 0) {
        return {};
    }

    const std::size_t target_k = std::min(k, levels_.size());
    std::size_t ef = (ef_search > 0) ? ef_search : params_.ef_search;
    ef = std::max(ef, target_k);
    if (rerank_k > 0 && has_raw()) {
        ef = std::max(ef, std::min(rerank_k, levels_.size()));
    }

    const PreparedQuery pq = quantizer_.prepare_query(query, 0, true);
    std::uint32_t curr = static_cast<std::uint32_t>(entry_point_);
    if (max_level_ > 0) {
        curr = greedy_descend_query(pq, curr, max_level_, 0, use_4bit);
    }

    if (!visited_pool_) {
        visited_pool_ = std::make_unique<VisitedListPool>(levels_.size());
    }
    VisitedGuard guard(*visited_pool_);
    std::vector<SearchResult> results = search_layer_query(
        pq, curr, ef, 0, use_4bit, two_stage, *guard.vl);

    if (rerank_k > 0 && has_raw()) {
        const std::size_t rr = std::min(rerank_k, results.size());
        results.resize(rr);
        for (SearchResult& r : results) {
            r.distance = distance_by_metric(
                query, raw_data_.data() + static_cast<std::size_t>(r.id) * dim_, dim_, params_.metric);
        }
        std::sort(results.begin(), results.end(),
                  [](const SearchResult& a, const SearchResult& b) {
                      if (a.distance != b.distance) {
                          return a.distance < b.distance;
                      }
                      return a.id < b.id;
                  });
    }

    if (results.size() > target_k) {
        results.resize(target_k);
    }
    return results;
}

std::vector<std::vector<SearchResult>> HNSWIndex::search_batch(
    const float* queries, std::size_t nq, std::size_t k,
    std::size_t ef_search, std::size_t rerank_k,
    bool use_4bit, bool two_stage, std::size_t num_threads) const {
    std::vector<std::vector<SearchResult>> all(nq);
    if (nq == 0) {
        return all;
    }
    const std::size_t threads = (num_threads == 0)
                                    ? std::max<std::size_t>(1, std::thread::hardware_concurrency())
                                    : num_threads;
    if (threads <= 1 || nq < 16) {
        for (std::size_t i = 0; i < nq; ++i) {
            all[i] = search(queries + i * dim_, k, ef_search, rerank_k, use_4bit, two_stage);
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
                all[i] = search(queries + i * dim_, k, ef_search, rerank_k, use_4bit, two_stage);
            }
        });
    }
    return all;
}

std::size_t HNSWIndex::graph_bytes() const noexcept {
    std::size_t total = levels_.size() * sizeof(int);
    total += level0_links_.size() * sizeof(std::uint32_t);
    for (const auto& node_layers : upper_links_) {
        for (const auto& adj : node_layers) {
            total += adj.size() * sizeof(std::uint32_t);
        }
    }
    return total;
}

std::size_t HNSWIndex::index_bytes() const noexcept {
    std::size_t total = quantizer_.quantized_total_bytes();
    total += quantizer_.centroid().size() * sizeof(float);
    total += quantizer_.rotation().storage_bytes();
    total += graph_bytes();
    total += raw_data_.size() * sizeof(float);
    return total;
}

void HNSWIndex::restore_state(std::size_t dim, HNSWParams params, RaBitQuantizer quantizer,
                              std::vector<float> raw_data, int max_level,
                              std::int32_t entry_point, std::vector<int> levels,
                              std::vector<std::uint32_t> level0_links,
                              std::vector<std::vector<std::vector<std::uint32_t>>> upper_links) {
    if (dim == 0 || params.m < 2 || levels.size() != upper_links.size()) {
        throw std::invalid_argument("invalid HNSW state");
    }
    const std::size_t n = levels.size();
    const std::size_t stride = 1 + params.m * 2;
    if (level0_links.size() != n * stride) {
        throw std::invalid_argument("invalid flat layer-0 link buffer size");
    }
    if (n == 0) {
        if (entry_point != -1 || max_level != -1) {
            throw std::invalid_argument("empty index must have entry_point and max_level equal to -1");
        }
    } else if (entry_point < 0 || static_cast<std::size_t>(entry_point) >= n || max_level < 0) {
        throw std::invalid_argument("invalid entry_point or max_level");
    }
    if (!raw_data.empty() && raw_data.size() != n * dim) {
        throw std::invalid_argument("invalid raw data size");
    }
    if (quantizer.count() != n || quantizer.dim() != dim) {
        throw std::invalid_argument("quantizer state does not match HNSW nodes");
    }
    dim_ = dim;
    params_ = params;
    level_mult_ = 1.0 / std::log(static_cast<double>(params_.m));
    quantizer_ = std::move(quantizer);
    raw_data_ = std::move(raw_data);
    max_level_ = max_level;
    entry_point_ = entry_point;
    levels_ = std::move(levels);
    level0_links_ = std::move(level0_links);
    upper_links_ = std::move(upper_links);
    visited_pool_ = std::make_unique<VisitedListPool>(n);
}

}
