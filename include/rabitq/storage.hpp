#pragma once

#include "rabitq/hnsw.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace rabitq {

void save_index(const HNSWIndex& index, const std::string& path);
HNSWIndex load_index(const std::string& path);

struct VectorDataset {
    std::size_t count = 0;
    std::size_t dim = 0;
    std::vector<float> data;
};

void save_fbin(const std::string& path, const float* data,
               std::size_t count, std::size_t dim);
VectorDataset load_fbin(const std::string& path);
VectorDataset load_csv_vectors(const std::string& path);

}
