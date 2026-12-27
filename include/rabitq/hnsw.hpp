#pragma once

#include "rabitq/quantizer.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace rabitq {

struct HNSWParams {
    std::size_t m = 16;
    std::size_t ef_construction = 100;
    std::size_t ef_search = 64;
    std::uint64_t seed = 42;
    bool keep_raw = true;
    std::size_t bits = 1;
    Metric metric = Metric::L2;
    RotationType rotation = RotationType::FWHT;
};

struct SearchResult {
    std::uint32_t id = 0;
    float distance = 0.0f;
};

struct VisitedList {
    std::vector<std::uint16_t> marks;
    std::uint16_t cur_tag = 0;

    explicit VisitedList(std::size_t capacity = 0) : marks(capacity, 0u), cur_tag(0u) {}

    void ensure_capacity(std::size_t capacity) {
        if (marks.size() < capacity) {
            marks.assign(capacity, 0u);
            cur_tag = 0u;
        }
    }

    void reset() noexcept {
        ++cur_tag;
        if (cur_tag == 0u) {
            std::fill(marks.begin(), marks.end(), static_cast<std::uint16_t>(0u));
            cur_tag = 1u;
        }
    }

    bool visited(std::uint32_t id) const noexcept {
        return marks[id] == cur_tag;
    }

    void mark(std::uint32_t id) noexcept {
        marks[id] = cur_tag;
    }
};

class VisitedListPool {
public:
    explicit VisitedListPool(std::size_t capacity = 0) : capacity_(capacity) {}

    void reset_capacity(std::size_t capacity) {
        std::lock_guard<std::mutex> lock(mu_);
        capacity_ = capacity;
        pool_.clear();
    }

    std::unique_ptr<VisitedList> acquire() {
        std::lock_guard<std::mutex> lock(mu_);
        if (!pool_.empty()) {
            auto vl = std::move(pool_.back());
            pool_.pop_back();
            vl->ensure_capacity(capacity_);
            vl->reset();
            return vl;
        }
        auto vl = std::make_unique<VisitedList>(capacity_);
        vl->reset();
        return vl;
    }

    void release(std::unique_ptr<VisitedList> vl) {
        if (!vl) {
            return;
        }
        std::lock_guard<std::mutex> lock(mu_);
        pool_.push_back(std::move(vl));
    }

private:
    std::size_t capacity_ = 0;
    mutable std::mutex mu_;
    std::vector<std::unique_ptr<VisitedList>> pool_;
};

class HNSWIndex {
public:
    HNSWIndex() = default;
    HNSWIndex(std::size_t dim, HNSWParams params);

    void build(const float* data, std::size_t count, std::size_t num_threads = 1);

    std::vector<SearchResult> search(const float* query, std::size_t k,
                                     std::size_t ef_search = 0,
                                     std::size_t rerank_k = 0,
                                     bool use_4bit = true,
                                     bool two_stage = true) const;

    std::vector<std::vector<SearchResult>> search_batch(const float* queries,
                                                        std::size_t nq,
                                                        std::size_t k,
                                                        std::size_t ef_search = 0,
                                                        std::size_t rerank_k = 0,
                                                        bool use_4bit = true,
                                                        bool two_stage = true,
                                                        std::size_t num_threads = 0) const;

    std::size_t dim() const noexcept { return dim_; }
    std::size_t size() const noexcept { return levels_.size(); }
    int max_level() const noexcept { return max_level_; }
    std::int32_t entry_point() const noexcept { return entry_point_; }
    const HNSWParams& params() const noexcept { return params_; }
    bool has_raw() const noexcept { return !raw_data_.empty(); }
    std::size_t max_m0() const noexcept { return params_.m * 2; }
    std::size_t level0_stride() const noexcept { return 1 + max_m0(); }

    const RaBitQuantizer& quantizer() const noexcept { return quantizer_; }
    const std::vector<float>& raw_data() const noexcept { return raw_data_; }
    const std::vector<int>& levels() const noexcept { return levels_; }
    const std::vector<std::uint32_t>& level0_links() const noexcept { return level0_links_; }
    const std::vector<std::vector<std::vector<std::uint32_t>>>& upper_links() const noexcept {
        return upper_links_;
    }

    const std::uint32_t* neighbor_ptr(std::uint32_t node, int level,
                                      std::uint32_t& out_count) const noexcept {
        if (level == 0) {
            const std::uint32_t* row = level0_links_.data()
                                     + static_cast<std::size_t>(node) * level0_stride();
            out_count = row[0];
            return row + 1;
        }
        const auto& vec = upper_links_[node][static_cast<std::size_t>(level - 1)];
        out_count = static_cast<std::uint32_t>(vec.size());
        return vec.data();
    }

    std::size_t graph_bytes() const noexcept;
    std::size_t index_bytes() const noexcept;
    std::size_t fp32_baseline_bytes() const noexcept {
        return levels_.size() * dim_ * sizeof(float);
    }

    void restore_state(std::size_t dim, HNSWParams params, RaBitQuantizer quantizer,
                       std::vector<float> raw_data, int max_level,
                       std::int32_t entry_point, std::vector<int> levels,
                       std::vector<std::uint32_t> level0_links,
                       std::vector<std::vector<std::vector<std::uint32_t>>> upper_links);

private:
    int sample_level(std::uint64_t& rng_state) const noexcept;
    std::size_t max_links(int level) const noexcept;
    float node_distance(std::uint32_t a, std::uint32_t b,
                        const float* build_raw) const noexcept;
    float query_node_distance(const PreparedQuery& pq, std::uint32_t node,
                              bool use_4bit, bool two_stage, float kth_dist) const noexcept;

    void set_neighbors(std::uint32_t node, int level,
                       const std::vector<std::uint32_t>& nbs) noexcept;

    std::vector<SearchResult> search_layer_build(const float* q_raw,
                                                 std::uint32_t entry,
                                                 std::size_t ef,
                                                 int level,
                                                 const float* build_raw,
                                                 VisitedList& vl) const;

    std::vector<SearchResult> search_layer_query(const PreparedQuery& pq,
                                                 std::uint32_t entry,
                                                 std::size_t ef,
                                                 int level,
                                                 bool use_4bit,
                                                 bool two_stage,
                                                 VisitedList& vl) const;

    std::vector<std::uint32_t> select_neighbors_heuristic(
        std::uint32_t base_id,
        std::vector<SearchResult> candidates,
        std::size_t limit,
        const float* build_raw) const;

    std::uint32_t greedy_descend_build(const float* q_raw,
                                       std::uint32_t curr, int from_level, int to_level,
                                       const float* build_raw) const noexcept;

    std::uint32_t greedy_descend_query(const PreparedQuery& pq, std::uint32_t curr,
                                       int from_level, int to_level,
                                       bool use_4bit) const noexcept;

    std::size_t dim_ = 0;
    HNSWParams params_{};
    double level_mult_ = 0.0;
    RaBitQuantizer quantizer_;
    std::vector<float> raw_data_;
    int max_level_ = -1;
    std::int32_t entry_point_ = -1;
    std::vector<int> levels_;
    std::vector<std::uint32_t> level0_links_;
    std::vector<std::vector<std::vector<std::uint32_t>>> upper_links_;
    mutable std::unique_ptr<VisitedListPool> visited_pool_;
};

}
