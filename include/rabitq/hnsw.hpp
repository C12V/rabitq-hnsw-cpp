#pragma once

#include "rabitq/quantizer.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rabitq {

struct HNSWParams {
    std::size_t m = 16;
    std::size_t ef_construction = 100;
    std::size_t ef_search = 64;
    std::uint64_t seed = 42;
    bool keep_raw = true;
};

struct SearchResult {
    std::uint32_t id = 0;
    float distance = 0.0f;
};

class HNSWIndex {
public:
    HNSWIndex() = default;
    HNSWIndex(std::size_t dim, HNSWParams params);

    void build(const float* data, std::size_t count);

    std::vector<SearchResult> search(const float* query, std::size_t k,
                                     std::size_t ef_search = 0,
                                     std::size_t rerank_k = 0,
                                     bool use_4bit = true) const;

    std::size_t dim() const noexcept { return dim_; }
    std::size_t size() const noexcept { return levels_.size(); }
    int max_level() const noexcept { return max_level_; }
    std::int32_t entry_point() const noexcept { return entry_point_; }
    const HNSWParams& params() const noexcept { return params_; }
    bool has_raw() const noexcept { return !raw_data_.empty(); }

    const RaBitQuantizer& quantizer() const noexcept { return quantizer_; }
    const std::vector<float>& raw_data() const noexcept { return raw_data_; }
    const std::vector<int>& levels() const noexcept { return levels_; }
    const std::vector<std::vector<std::vector<std::uint32_t>>>& links() const noexcept {
        return links_;
    }

    std::size_t index_bytes() const noexcept;
    std::size_t fp32_baseline_bytes() const noexcept {
        return levels_.size() * dim_ * sizeof(float);
    }

    void restore_state(std::size_t dim, HNSWParams params, RaBitQuantizer quantizer,
                       std::vector<float> raw_data, int max_level,
                       std::int32_t entry_point, std::vector<int> levels,
                       std::vector<std::vector<std::vector<std::uint32_t>>> links);

private:
    int sample_level(std::uint64_t& rng_state) const noexcept;
    std::size_t max_links(int level) const noexcept;
    float node_distance(std::uint32_t a, std::uint32_t b,
                        const float* build_raw) const noexcept;
    float query_node_distance(const PreparedQuery& pq, std::uint32_t node,
                              bool use_4bit) const noexcept;

    std::vector<SearchResult> search_layer_build(const PreparedQuery& pq,
                                                 const float* q_raw,
                                                 std::uint32_t entry,
                                                 std::size_t ef,
                                                 int level,
                                                 const float* build_raw) const;

    std::vector<SearchResult> search_layer_query(const PreparedQuery& pq,
                                                 std::uint32_t entry,
                                                 std::size_t ef,
                                                 int level,
                                                 bool use_4bit) const;

    std::vector<std::uint32_t> select_neighbors_heuristic(
        std::uint32_t base_id,
        std::vector<SearchResult> candidates,
        std::size_t limit,
        const float* build_raw) const;

    std::uint32_t greedy_descend_build(const PreparedQuery& pq, const float* q_raw,
                                       std::uint32_t curr, int from_level, int to_level,
                                       const float* build_raw) const;

    std::uint32_t greedy_descend_query(const PreparedQuery& pq, std::uint32_t curr,
                                       int from_level, int to_level,
                                       bool use_4bit) const;

    std::size_t dim_ = 0;
    HNSWParams params_{};
    double level_mult_ = 0.0;
    RaBitQuantizer quantizer_;
    std::vector<float> raw_data_;
    int max_level_ = -1;
    std::int32_t entry_point_ = -1;
    std::vector<int> levels_;
    std::vector<std::vector<std::vector<std::uint32_t>>> links_;
};

}
