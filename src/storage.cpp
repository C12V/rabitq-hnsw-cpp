#include "rabitq/storage.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace rabitq {

namespace {

inline constexpr std::uint32_t kMagic = 0x51544252u;
inline constexpr std::uint32_t kFormatVersion = 1u;

class ChecksumStream {
public:
    void feed(const void* data, std::size_t len) noexcept {
        const auto* bytes = static_cast<const std::uint8_t*>(data);
        for (std::size_t i = 0; i < len; ++i) {
            hash_ ^= bytes[i];
            hash_ *= 1099511628211ULL;
        }
    }
    std::uint64_t value() const noexcept { return hash_; }

private:
    std::uint64_t hash_ = 14695981039346656037ULL;
};

template <typename T>
void write_pod(std::ostream& out, ChecksumStream& cs, const T& val) {
    out.write(reinterpret_cast<const char*>(&val), sizeof(T));
    if (!out) {
        throw std::runtime_error("failed to write index stream");
    }
    cs.feed(&val, sizeof(T));
}

template <typename T>
void write_vec(std::ostream& out, ChecksumStream& cs, const std::vector<T>& vec) {
    if (vec.empty()) {
        return;
    }
    const std::size_t bytes = vec.size() * sizeof(T);
    out.write(reinterpret_cast<const char*>(vec.data()), static_cast<std::streamsize>(bytes));
    if (!out) {
        throw std::runtime_error("failed to write vector payload");
    }
    cs.feed(vec.data(), bytes);
}

template <typename T>
T read_pod(std::istream& in, ChecksumStream& cs) {
    T val{};
    in.read(reinterpret_cast<char*>(&val), sizeof(T));
    if (!in) {
        throw std::runtime_error("unexpected end of index stream");
    }
    cs.feed(&val, sizeof(T));
    return val;
}

template <typename T>
void read_vec(std::istream& in, ChecksumStream& cs, std::vector<T>& vec, std::size_t count) {
    vec.resize(count);
    if (count == 0) {
        return;
    }
    const std::size_t bytes = count * sizeof(T);
    in.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(bytes));
    if (!in) {
        throw std::runtime_error("unexpected end of vector payload");
    }
    cs.feed(vec.data(), bytes);
}

}

void save_index(const HNSWIndex& index, const std::string& path) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open output file: " + path);
    }

    ChecksumStream cs;
    const auto& q = index.quantizer();
    const auto& p = index.params();
    const std::uint64_t dim = static_cast<std::uint64_t>(index.dim());
    const std::uint64_t count = static_cast<std::uint64_t>(index.size());
    const std::uint64_t words = static_cast<std::uint64_t>(q.words_per_vec());
    const std::uint64_t m = static_cast<std::uint64_t>(p.m);
    const std::uint64_t efc = static_cast<std::uint64_t>(p.ef_construction);
    const std::uint64_t efs = static_cast<std::uint64_t>(p.ef_search);
    const std::uint8_t has_raw = index.has_raw() ? 1u : 0u;
    const std::int32_t max_level = index.max_level();
    const std::int32_t entry_point = index.entry_point();

    write_pod(out, cs, kMagic);
    write_pod(out, cs, kFormatVersion);
    write_pod(out, cs, dim);
    write_pod(out, cs, count);
    write_pod(out, cs, words);
    write_pod(out, cs, m);
    write_pod(out, cs, efc);
    write_pod(out, cs, efs);
    write_pod(out, cs, p.seed);
    write_pod(out, cs, max_level);
    write_pod(out, cs, entry_point);
    write_pod(out, cs, has_raw);

    write_vec(out, cs, q.centroid());
    write_vec(out, cs, q.rotation().pt_data);
    write_vec(out, cs, q.codes());
    write_vec(out, cs, q.norms());
    write_vec(out, cs, q.o_bar_dot_o());

    if (has_raw) {
        write_vec(out, cs, index.raw_data());
    }

    const auto& levels = index.levels();
    const auto& links = index.links();
    for (std::size_t i = 0; i < count; ++i) {
        const std::int32_t lvl = levels[i];
        write_pod(out, cs, lvl);
        for (int lc = 0; lc <= lvl; ++lc) {
            const auto& adj = links[i][static_cast<std::size_t>(lc)];
            const std::uint32_t deg = static_cast<std::uint32_t>(adj.size());
            write_pod(out, cs, deg);
            write_vec(out, cs, adj);
        }
    }

    const std::uint64_t digest = cs.value();
    out.write(reinterpret_cast<const char*>(&digest), sizeof(digest));
    if (!out) {
        throw std::runtime_error("failed to write index checksum");
    }
}

HNSWIndex load_index(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open index file: " + path);
    }

    ChecksumStream cs;
    const std::uint32_t magic = read_pod<std::uint32_t>(in, cs);
    if (magic != kMagic) {
        throw std::runtime_error("invalid index magic header");
    }
    const std::uint32_t version = read_pod<std::uint32_t>(in, cs);
    if (version != kFormatVersion) {
        throw std::runtime_error("unsupported index format version");
    }

    const std::uint64_t dim = read_pod<std::uint64_t>(in, cs);
    const std::uint64_t count = read_pod<std::uint64_t>(in, cs);
    const std::uint64_t words = read_pod<std::uint64_t>(in, cs);
    const std::uint64_t m = read_pod<std::uint64_t>(in, cs);
    const std::uint64_t efc = read_pod<std::uint64_t>(in, cs);
    const std::uint64_t efs = read_pod<std::uint64_t>(in, cs);
    const std::uint64_t seed = read_pod<std::uint64_t>(in, cs);
    const std::int32_t max_level = read_pod<std::int32_t>(in, cs);
    const std::int32_t entry_point = read_pod<std::int32_t>(in, cs);
    const std::uint8_t has_raw = read_pod<std::uint8_t>(in, cs);

    if (dim == 0 || words != (dim + 63) / 64 || m < 2) {
        throw std::runtime_error("corrupted index metadata");
    }

    std::vector<float> centroid;
    OrthogonalMatrix rot;
    rot.dim = static_cast<std::size_t>(dim);
    std::vector<std::uint64_t> codes;
    std::vector<float> norms;
    std::vector<float> o_bar_dot_o;

    read_vec(in, cs, centroid, static_cast<std::size_t>(dim));
    read_vec(in, cs, rot.pt_data, static_cast<std::size_t>(dim * dim));
    read_vec(in, cs, codes, static_cast<std::size_t>(count * words));
    read_vec(in, cs, norms, static_cast<std::size_t>(count));
    read_vec(in, cs, o_bar_dot_o, static_cast<std::size_t>(count));

    std::vector<float> raw;
    if (has_raw) {
        read_vec(in, cs, raw, static_cast<std::size_t>(count * dim));
    }

    std::vector<int> levels(static_cast<std::size_t>(count), 0);
    std::vector<std::vector<std::vector<std::uint32_t>>> links(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < count; ++i) {
        const std::int32_t lvl = read_pod<std::int32_t>(in, cs);
        if (lvl < 0 || lvl > max_level) {
            throw std::runtime_error("invalid node level in index");
        }
        levels[i] = lvl;
        links[i].resize(static_cast<std::size_t>(lvl + 1));
        for (int lc = 0; lc <= lvl; ++lc) {
            const std::uint32_t deg = read_pod<std::uint32_t>(in, cs);
            read_vec(in, cs, links[i][static_cast<std::size_t>(lc)], deg);
            for (std::uint32_t nb : links[i][static_cast<std::size_t>(lc)]) {
                if (nb >= count) {
                    throw std::runtime_error("neighbor id out of bounds in index");
                }
            }
        }
    }

    std::uint64_t stored_digest = 0;
    in.read(reinterpret_cast<char*>(&stored_digest), sizeof(stored_digest));
    if (!in || stored_digest != cs.value()) {
        throw std::runtime_error("index checksum mismatch");
    }

    RaBitQuantizer quantizer;
    quantizer.set_encoded_state(static_cast<std::size_t>(dim), seed, std::move(centroid),
                                std::move(rot), std::move(codes), std::move(norms),
                                std::move(o_bar_dot_o));

    HNSWParams params;
    params.m = static_cast<std::size_t>(m);
    params.ef_construction = static_cast<std::size_t>(efc);
    params.ef_search = static_cast<std::size_t>(efs);
    params.seed = seed;
    params.keep_raw = (has_raw != 0);

    HNSWIndex idx;
    idx.restore_state(static_cast<std::size_t>(dim), params, std::move(quantizer),
                      std::move(raw), max_level, entry_point, std::move(levels),
                      std::move(links));
    return idx;
}

void save_fbin(const std::string& path, const float* data,
               std::size_t count, std::size_t dim) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        throw std::runtime_error("cannot open fbin output: " + path);
    }
    const std::uint32_t n = static_cast<std::uint32_t>(count);
    const std::uint32_t d = static_cast<std::uint32_t>(dim);
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    out.write(reinterpret_cast<const char*>(&d), sizeof(d));
    if (count > 0 && dim > 0) {
        out.write(reinterpret_cast<const char*>(data),
                  static_cast<std::streamsize>(count * dim * sizeof(float)));
    }
    if (!out) {
        throw std::runtime_error("failed to write fbin payload");
    }
}

VectorDataset load_fbin(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("cannot open fbin file: " + path);
    }
    std::uint32_t n = 0;
    std::uint32_t d = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    in.read(reinterpret_cast<char*>(&d), sizeof(d));
    if (!in || d == 0) {
        throw std::runtime_error("invalid fbin header");
    }
    VectorDataset ds;
    ds.count = n;
    ds.dim = d;
    ds.data.resize(static_cast<std::size_t>(n) * static_cast<std::size_t>(d));
    if (!ds.data.empty()) {
        in.read(reinterpret_cast<char*>(ds.data.data()),
                static_cast<std::streamsize>(ds.data.size() * sizeof(float)));
        if (!in) {
            throw std::runtime_error("truncated fbin payload");
        }
    }
    return ds;
}

VectorDataset load_csv_vectors(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("cannot open csv file: " + path);
    }
    VectorDataset ds;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) {
            continue;
        }
        std::vector<float> row;
        std::stringstream ss(line);
        std::string token;
        while (std::getline(ss, token, ',')) {
            if (!token.empty()) {
                row.push_back(std::stof(token));
            }
        }
        if (row.empty()) {
            continue;
        }
        if (ds.dim == 0) {
            ds.dim = row.size();
        } else if (row.size() != ds.dim) {
            throw std::runtime_error("inconsistent vector dimension in csv");
        }
        ds.data.insert(ds.data.end(), row.begin(), row.end());
        ++ds.count;
    }
    return ds;
}

}
