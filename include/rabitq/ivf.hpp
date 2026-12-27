#pragma once

#include "rabitq/hnsw.hpp"
#include "rabitq/linalg.hpp"
#include "rabitq/quantizer.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rabitq {

struct IVFParams {
    std::size_t nlist = 64;
    std::size_t nprobe = 12;
    std::size_t kmeans_iters = 15;
    std::size_t bits = 4;
    Metric metric = Metric::L2;
    RotationType rotation = RotationType::FWHT;
    std::uint64_t seed = 42;
    bool keep_raw = false;
};

class IVFRaBitQIndex {
public:
    IVFRaBitQIndex() = default;
    IVFRaBitQIndex(std::size_t dim, IVFParams params);

    void build(const float* data, std::size_t count, std::size_t num_threads = 0);

    std::vector<SearchResult> search(const float* query, std::size_t k,
                                     std::size_t nprobe = 0,
                                     std::size_t rerank_k = 0,
                                     bool two_stage = true) const;

    std::vector<std::vector<SearchResult>> search_batch(const float* queries,
                                                        std::size_t nq,
                                                        std::size_t k,
                                                        std::size_t nprobe = 0,
                                                        std::size_t rerank_k = 0,
                                                        bool two_stage = true,
                                                        std::size_t num_threads = 0) const;

    std::size_t dim() const noexcept { return dim_; }
    std::size_t padded_dim() const noexcept { return padded_dim_; }
    std::size_t size() const noexcept { return count_; }
    std::size_t nlist() const noexcept { return centroids_.size() / (dim_ ? dim_ : 1); }
    const IVFParams& params() const noexcept { return params_; }
    bool has_raw() const noexcept { return !raw_data_.empty(); }

    std::size_t code_bytes() const noexcept;
    std::size_t quantized_total_bytes() const noexcept;
    std::size_t index_bytes() const noexcept;

private:
    struct ClusterList {
        std::vector<std::uint32_t> ids;
        std::vector<std::uint8_t> packed_sign;
        std::vector<std::uint64_t> ex_planes;
        std::vector<std::uint8_t> ex_u7;
        std::vector<float> f_add;
        std::vector<float> f_rescale_1;
        std::vector<float> f_error_1;
        std::vector<float> f_rescale_ex;
        std::vector<float> f_error_ex;
        std::vector<std::uint16_t> pop_b;
        std::vector<std::uint32_t> sum_c;
        float max_radius = 0.0f;
    };

    float eval_cluster_stage2_float(const ClusterList& cl, std::size_t local_idx,
                                    const float* q_rot_res) const noexcept;

    std::size_t dim_ = 0;
    std::size_t padded_dim_ = 0;
    std::size_t words_ = 0;
    std::size_t count_ = 0;
    IVFParams params_{};
    RaBitQuantizer helper_;
    std::vector<float> centroids_;
    std::vector<float> rotated_centroids_;
    std::vector<ClusterList> lists_;
    std::vector<float> raw_data_;
};

}
