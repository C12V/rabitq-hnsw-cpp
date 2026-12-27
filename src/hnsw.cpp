#include "rabitq/hnsw.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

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

}

HNSWIndex::HNSWIndex(std::size_t dim, HNSWParams params)
    : dim_(dim), params_(params), quantizer_(dim, params.seed) {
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
    return (level == 0) ? (params_.m * 2) : params_.m;
}

float HNSWIndex::node_distance(std::uint32_t a, std::uint32_t b,
                               const float* build_raw) const noexcept {
    return l2_distance_sq(build_raw + static_cast<std::size_t>(a) * dim_,
                          build_raw + static_cast<std::size_t>(b) * dim_,
                          dim_);
}

float HNSWIndex::query_node_distance(const PreparedQuery& pq, std::uint32_t node,
                                     bool use_4bit) const noexcept {
    return use_4bit ? quantizer_.estimate_l2_sq_4bit(node, pq, true)
                    : quantizer_.estimate_l2_sq_float(node, pq, true);
}

std::uint32_t HNSWIndex::greedy_descend_build(const PreparedQuery&, const float* q_raw,
                                              std::uint32_t curr, int from_level, int to_level,
                                              const float* build_raw) const {
    float curr_dist = l2_distance_sq(q_raw, build_raw + static_cast<std::size_t>(curr) * dim_, dim_);
    for (int lvl = from_level; lvl > to_level; --lvl) {
        bool improved = true;
        while (improved) {
            improved = false;
            for (std::uint32_t nb : links_[curr][lvl]) {
                const float d = l2_distance_sq(q_raw, build_raw + static_cast<std::size_t>(nb) * dim_, dim_);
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
                                              bool use_4bit) const {
    float curr_dist = query_node_distance(pq, curr, use_4bit);
    for (int lvl = from_level; lvl > to_level; --lvl) {
        bool improved = true;
        while (improved) {
            improved = false;
            for (std::uint32_t nb : links_[curr][lvl]) {
                const float d = query_node_distance(pq, nb, use_4bit);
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

std::vector<SearchResult> HNSWIndex::search_layer_build(const PreparedQuery&,
                                                        const float* q_raw,
                                                        std::uint32_t entry,
                                                        std::size_t ef,
                                                        int level,
                                                        const float* build_raw) const {
    std::vector<std::uint8_t> visited(links_.size(), 0);
    visited[entry] = 1;

    const float entry_dist = l2_distance_sq(q_raw, build_raw + static_cast<std::size_t>(entry) * dim_, dim_);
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
        for (std::uint32_t nb : links_[curr.id][level]) {
            if (visited[nb]) {
                continue;
            }
            visited[nb] = 1;
            const float d = l2_distance_sq(q_raw, build_raw + static_cast<std::size_t>(nb) * dim_, dim_);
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
                                                        bool use_4bit) const {
    std::vector<std::uint8_t> visited(levels_.size(), 0);
    visited[entry] = 1;

    const float entry_dist = query_node_distance(pq, entry, use_4bit);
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
        for (std::uint32_t nb : links_[curr.id][level]) {
            if (visited[nb]) {
                continue;
            }
            visited[nb] = 1;
            const float d = query_node_distance(pq, nb, use_4bit);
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

void HNSWIndex::build(const float* data, std::size_t count) {
    if (dim_ == 0) {
        throw std::logic_error("index dimension is not initialized");
    }
    levels_.clear();
    links_.clear();
    raw_data_.clear();
    max_level_ = -1;
    entry_point_ = -1;

    quantizer_ = RaBitQuantizer(dim_, params_.seed);
    quantizer_.fit(data, count);
    quantizer_.encode_batch(data, count);

    if (count == 0) {
        return;
    }

    if (params_.keep_raw) {
        raw_data_.assign(data, data + count * dim_);
    }

    levels_.resize(count, 0);
    links_.resize(count);

    std::uint64_t rng = params_.seed ^ 0x517cc1b727220a95ULL;
    PreparedQuery dummy_pq;

    for (std::size_t i = 0; i < count; ++i) {
        const std::uint32_t id = static_cast<std::uint32_t>(i);
        const int lvl = sample_level(rng);
        levels_[i] = lvl;
        links_[i].resize(static_cast<std::size_t>(lvl + 1));

        if (entry_point_ < 0) {
            entry_point_ = static_cast<std::int32_t>(id);
            max_level_ = lvl;
            continue;
        }

        const float* vec = data + i * dim_;
        std::uint32_t curr = static_cast<std::uint32_t>(entry_point_);
        if (max_level_ > lvl) {
            curr = greedy_descend_build(dummy_pq, vec, curr, max_level_, lvl, data);
        }

        const int top = std::min(lvl, max_level_);
        for (int lc = top; lc >= 0; --lc) {
            auto found = search_layer_build(dummy_pq, vec, curr, params_.ef_construction, lc, data);
            const std::size_t limit = max_links(lc);
            auto neighbors = select_neighbors_heuristic(id, found, limit, data);
            links_[id][lc] = neighbors;

            for (std::uint32_t nb : neighbors) {
                auto& nb_links = links_[nb][lc];
                nb_links.push_back(id);
                if (nb_links.size() > limit) {
                    std::vector<SearchResult> nb_cands;
                    nb_cands.reserve(nb_links.size());
                    for (std::uint32_t x : nb_links) {
                        nb_cands.push_back({x, node_distance(nb, x, data)});
                    }
                    nb_links = select_neighbors_heuristic(nb, std::move(nb_cands), limit, data);
                }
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
}

std::vector<SearchResult> HNSWIndex::search(const float* query, std::size_t k,
                                            std::size_t ef_search,
                                            std::size_t rerank_k,
                                            bool use_4bit) const {
    if (levels_.empty() || entry_point_ < 0 || k == 0) {
        return {};
    }

    const std::size_t target_k = std::min(k, levels_.size());
    std::size_t ef = (ef_search > 0) ? ef_search : params_.ef_search;
    ef = std::max(ef, target_k);
    if (rerank_k > 0 && has_raw()) {
        ef = std::max(ef, std::min(rerank_k, levels_.size()));
    }

    const PreparedQuery pq = quantizer_.prepare_query(query, params_.seed ^ 0x9e3779b97f4a7c15ULL, true);
    std::uint32_t curr = static_cast<std::uint32_t>(entry_point_);
    if (max_level_ > 0) {
        curr = greedy_descend_query(pq, curr, max_level_, 0, use_4bit);
    }

    std::vector<SearchResult> results = search_layer_query(pq, curr, ef, 0, use_4bit);
    if (rerank_k > 0 && has_raw()) {
        const std::size_t rr = std::min(rerank_k, results.size());
        results.resize(rr);
        for (SearchResult& r : results) {
            r.distance = l2_distance_sq(query, raw_data_.data() + static_cast<std::size_t>(r.id) * dim_, dim_);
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

std::size_t HNSWIndex::index_bytes() const noexcept {
    std::size_t total = quantizer_.quantized_total_bytes();
    total += quantizer_.centroid().size() * sizeof(float);
    total += quantizer_.rotation().pt_data.size() * sizeof(float);
    total += levels_.size() * sizeof(int);
    for (const auto& node_layers : links_) {
        for (const auto& adj : node_layers) {
            total += adj.size() * sizeof(std::uint32_t);
        }
    }
    total += raw_data_.size() * sizeof(float);
    return total;
}

void HNSWIndex::restore_state(std::size_t dim, HNSWParams params, RaBitQuantizer quantizer,
                              std::vector<float> raw_data, int max_level,
                              std::int32_t entry_point, std::vector<int> levels,
                              std::vector<std::vector<std::vector<std::uint32_t>>> links) {
    if (dim == 0 || params.m < 2 || levels.size() != links.size()) {
        throw std::invalid_argument("invalid HNSW state");
    }
    if (!raw_data.empty() && raw_data.size() != levels.size() * dim) {
        throw std::invalid_argument("invalid raw data size");
    }
    if (quantizer.count() != levels.size() || quantizer.dim() != dim) {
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
    links_ = std::move(links);
}

}
