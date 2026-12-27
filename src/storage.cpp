#include "rabitq/storage.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace rabitq {

namespace {

inline constexpr std::uint32_t kMagic = 0x51544252u;
inline constexpr std::uint32_t kFormatVersion = 2u;
inline constexpr std::uint64_t kMaxFileBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr std::uint64_t kMaxDim = 65535ULL;
inline constexpr std::uint64_t kMaxNodes = 100000000ULL;
inline constexpr std::uint64_t kMaxM = 1024ULL;
inline constexpr std::int32_t kMaxAllowedLevel = 64;

inline constexpr std::uint64_t kHeaderSize =
    2 * sizeof(std::uint32_t)
    + 8 * sizeof(std::uint64_t)
    + 2 * sizeof(std::int32_t)
    + 4 * sizeof(std::uint8_t);

bool checked_mul(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<std::uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

bool checked_add(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

bool is_power_of_two(std::uint64_t x) noexcept {
    return x > 0 && (x & (x - 1)) == 0;
}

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
T read_pod(std::istream& in, std::uint64_t& remaining) {
    if (remaining < sizeof(T)) {
        throw std::runtime_error("unexpected end of index stream");
    }
    T val{};
    in.read(reinterpret_cast<char*>(&val), sizeof(T));
    if (!in) {
        throw std::runtime_error("unexpected end of index stream");
    }
    remaining -= sizeof(T);
    return val;
}

template <typename T>
void read_vec(std::istream& in, std::vector<T>& vec, std::uint64_t count, std::uint64_t& remaining) {
    std::uint64_t bytes = 0;
    if (!checked_mul(count, sizeof(T), bytes) || bytes > remaining) {
        throw std::runtime_error("index payload size exceeds file bounds");
    }
    vec.resize(static_cast<std::size_t>(count));
    if (bytes == 0) {
        return;
    }
    in.read(reinterpret_cast<char*>(vec.data()), static_cast<std::streamsize>(bytes));
    if (!in) {
        throw std::runtime_error("unexpected end of vector payload");
    }
    remaining -= bytes;
}

bool verify_file_checksum(std::ifstream& in, std::uint64_t payload_bytes) {
    in.seekg(0, std::ios::beg);
    if (!in) {
        return false;
    }
    ChecksumStream cs;
    std::vector<char> buf(65536);
    std::uint64_t left = payload_bytes;
    while (left > 0) {
        const std::size_t chunk = static_cast<std::size_t>(std::min<std::uint64_t>(left, buf.size()));
        in.read(buf.data(), static_cast<std::streamsize>(chunk));
        if (!in) {
            return false;
        }
        cs.feed(buf.data(), chunk);
        left -= chunk;
    }
    std::uint64_t stored = 0;
    in.read(reinterpret_cast<char*>(&stored), sizeof(stored));
    if (!in) {
        return false;
    }
    return stored == cs.value();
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
    const std::uint64_t padded_dim = static_cast<std::uint64_t>(q.padded_dim());
    const std::uint64_t count = static_cast<std::uint64_t>(index.size());
    const std::uint64_t words = static_cast<std::uint64_t>(q.words_per_vec());
    const std::uint64_t m = static_cast<std::uint64_t>(p.m);
    const std::uint64_t efc = static_cast<std::uint64_t>(p.ef_construction);
    const std::uint64_t efs = static_cast<std::uint64_t>(p.ef_search);
    const std::uint8_t bits = static_cast<std::uint8_t>(q.bits());
    const std::uint8_t metric = static_cast<std::uint8_t>(q.metric());
    const std::uint8_t rot_type = static_cast<std::uint8_t>(q.rotation_type());
    const std::uint8_t has_raw = index.has_raw() ? 1u : 0u;
    const std::int32_t max_level = index.max_level();
    const std::int32_t entry_point = index.entry_point();

    write_pod(out, cs, kMagic);
    write_pod(out, cs, kFormatVersion);
    write_pod(out, cs, dim);
    write_pod(out, cs, padded_dim);
    write_pod(out, cs, count);
    write_pod(out, cs, words);
    write_pod(out, cs, m);
    write_pod(out, cs, efc);
    write_pod(out, cs, efs);
    write_pod(out, cs, p.seed);
    write_pod(out, cs, max_level);
    write_pod(out, cs, entry_point);
    write_pod(out, cs, bits);
    write_pod(out, cs, metric);
    write_pod(out, cs, rot_type);
    write_pod(out, cs, has_raw);

    write_vec(out, cs, q.centroid());
    if (q.rotation_type() == RotationType::FWHT) {
        write_vec(out, cs, q.rotation().fwht.signs);
    } else {
        write_vec(out, cs, q.rotation().matrix.pt_data);
    }
    write_vec(out, cs, q.codes());
    write_vec(out, cs, q.ex_codes());
    write_vec(out, cs, q.ex_u7_codes());
    write_vec(out, cs, q.norms());
    write_vec(out, cs, q.o_bar_dot_o());
    write_vec(out, cs, q.alpha_ex());
    write_vec(out, cs, q.f_add());
    write_vec(out, cs, q.f_rescale_1());
    write_vec(out, cs, q.f_error_1());
    write_vec(out, cs, q.pop_b());
    if (q.bits() > 1) {
        write_vec(out, cs, q.f_rescale_ex());
        write_vec(out, cs, q.f_error_ex());
        write_vec(out, cs, q.sum_c());
    }

    if (has_raw) {
        write_vec(out, cs, index.raw_data());
    }

    write_vec(out, cs, index.level0_links());
    const auto& levels = index.levels();
    const auto& upper = index.upper_links();
    for (std::size_t i = 0; i < count; ++i) {
        const std::int32_t lvl = levels[i];
        write_pod(out, cs, lvl);
        for (int lc = 1; lc <= lvl; ++lc) {
            const auto& adj = upper[i][static_cast<std::size_t>(lc - 1)];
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

    in.seekg(0, std::ios::end);
    const std::streamoff end_pos = in.tellg();
    if (end_pos < static_cast<std::streamoff>(kHeaderSize + sizeof(std::uint64_t))) {
        throw std::runtime_error("index file is truncated");
    }
    const std::uint64_t file_size = static_cast<std::uint64_t>(end_pos);
    if (file_size > kMaxFileBytes) {
        throw std::runtime_error("index file exceeds maximum allowed size");
    }

    const std::uint64_t payload_bytes = file_size - sizeof(std::uint64_t);
    if (!verify_file_checksum(in, payload_bytes)) {
        throw std::runtime_error("index checksum mismatch");
    }

    in.seekg(0, std::ios::beg);
    std::uint64_t remaining = payload_bytes;

    const std::uint32_t magic = read_pod<std::uint32_t>(in, remaining);
    if (magic != kMagic) {
        throw std::runtime_error("invalid index magic header");
    }
    const std::uint32_t version = read_pod<std::uint32_t>(in, remaining);
    if (version != kFormatVersion) {
        throw std::runtime_error("unsupported index format version");
    }

    const std::uint64_t dim = read_pod<std::uint64_t>(in, remaining);
    const std::uint64_t padded_dim = read_pod<std::uint64_t>(in, remaining);
    const std::uint64_t count = read_pod<std::uint64_t>(in, remaining);
    const std::uint64_t words = read_pod<std::uint64_t>(in, remaining);
    const std::uint64_t m = read_pod<std::uint64_t>(in, remaining);
    const std::uint64_t efc = read_pod<std::uint64_t>(in, remaining);
    const std::uint64_t efs = read_pod<std::uint64_t>(in, remaining);
    const std::uint64_t seed = read_pod<std::uint64_t>(in, remaining);
    const std::int32_t max_level = read_pod<std::int32_t>(in, remaining);
    const std::int32_t entry_point = read_pod<std::int32_t>(in, remaining);
    const std::uint8_t bits = read_pod<std::uint8_t>(in, remaining);
    const std::uint8_t metric = read_pod<std::uint8_t>(in, remaining);
    const std::uint8_t rot_type = read_pod<std::uint8_t>(in, remaining);
    const std::uint8_t has_raw = read_pod<std::uint8_t>(in, remaining);

    if (dim == 0 || dim > kMaxDim || padded_dim < dim || padded_dim > kMaxDim) {
        throw std::runtime_error("invalid index dimension");
    }
    if (!RaBitQuantizer::is_valid_bits(bits) || metric > 1u || rot_type > 1u || has_raw > 1u) {
        throw std::runtime_error("invalid index encoding metadata");
    }
    if (rot_type == static_cast<std::uint8_t>(RotationType::FWHT)) {
        if (!is_power_of_two(padded_dim) || padded_dim != next_power_of_two(static_cast<std::size_t>(dim))) {
            throw std::runtime_error("invalid FWHT padded dimension");
        }
    } else if (padded_dim != dim || dim > 256) {
        throw std::runtime_error("invalid Householder matrix dimension");
    }
    if (words != (padded_dim + 63) / 64 || m < 2 || m > kMaxM || count > kMaxNodes) {
        throw std::runtime_error("corrupted index metadata");
    }
    if (count == 0) {
        if (entry_point != -1 || max_level != -1) {
            throw std::runtime_error("invalid entry_point for empty index");
        }
    } else {
        if (entry_point < 0 || static_cast<std::uint64_t>(entry_point) >= count ||
            max_level < 0 || max_level > kMaxAllowedLevel) {
            throw std::runtime_error("invalid entry_point or max_level");
        }
    }

    const std::uint64_t ex_planes = (bits > 1 && bits < 8) ? (static_cast<std::uint64_t>(bits) - 1) : 0ULL;
    const std::uint64_t u7b = (bits == 8) ? (((padded_dim + 7) / 8) * 7) : 0ULL;
    const std::uint64_t rot_bytes = (rot_type == static_cast<std::uint8_t>(RotationType::FWHT))
                                        ? (FWHTRotation::kRounds * padded_dim)
                                        : (dim * dim * sizeof(float));
    const std::uint64_t stride0 = 1ULL + m * 2ULL;

    std::uint64_t min_bytes = 0;
    std::uint64_t tmp = 0;
    auto add_field = [&](std::uint64_t a, std::uint64_t b) {
        if (!checked_mul(a, b, tmp) || !checked_add(min_bytes, tmp, min_bytes)) {
            throw std::runtime_error("overflow in index payload size");
        }
    };
    add_field(dim, sizeof(float));
    add_field(rot_bytes, 1);
    add_field(count * words, sizeof(std::uint64_t));
    add_field(count * ex_planes, words * sizeof(std::uint64_t));
    add_field(count, u7b);
    add_field(count, 5 * sizeof(float) + sizeof(std::uint16_t));
    if (bits > 1) {
        add_field(count, 2 * sizeof(float) + sizeof(std::uint32_t));
    }
    if (has_raw) {
        add_field(count, dim * sizeof(float));
    }
    add_field(count, stride0 * sizeof(std::uint32_t));
    add_field(count, sizeof(std::int32_t));
    if (min_bytes > remaining) {
        throw std::runtime_error("index file smaller than declared payload");
    }

    RaBitQuantizer::SerializedState qs;
    qs.dim = static_cast<std::size_t>(dim);
    qs.padded_dim = static_cast<std::size_t>(padded_dim);
    qs.bits = bits;
    qs.metric = static_cast<Metric>(metric);
    qs.seed = seed;
    read_vec(in, qs.centroid, dim, remaining);

    qs.rotation.type = static_cast<RotationType>(rot_type);
    qs.rotation.in_dim = static_cast<std::size_t>(dim);
    qs.rotation.out_dim = static_cast<std::size_t>(padded_dim);
    if (qs.rotation.type == RotationType::FWHT) {
        qs.rotation.fwht.dim = static_cast<std::size_t>(dim);
        qs.rotation.fwht.padded_dim = static_cast<std::size_t>(padded_dim);
        read_vec(in, qs.rotation.fwht.signs, FWHTRotation::kRounds * padded_dim, remaining);
    } else {
        qs.rotation.matrix.dim = static_cast<std::size_t>(dim);
        read_vec(in, qs.rotation.matrix.pt_data, dim * dim, remaining);
    }

    std::uint64_t sign_cnt = 0;
    std::uint64_t ex_cnt = 0;
    std::uint64_t u7_cnt = 0;
    if (!checked_mul(count, words, sign_cnt) ||
        !checked_mul(sign_cnt, ex_planes, ex_cnt) ||
        !checked_mul(count, u7b, u7_cnt)) {
        throw std::runtime_error("overflow in quantized code counts");
    }
    read_vec(in, qs.sign_codes, sign_cnt, remaining);
    read_vec(in, qs.ex_codes, ex_cnt, remaining);
    read_vec(in, qs.ex_u7_codes, u7_cnt, remaining);
    read_vec(in, qs.norms, count, remaining);
    read_vec(in, qs.alpha_1, count, remaining);
    read_vec(in, qs.alpha_ex, count, remaining);
    read_vec(in, qs.f_add, count, remaining);
    read_vec(in, qs.f_rescale_1, count, remaining);
    read_vec(in, qs.f_error_1, count, remaining);
    read_vec(in, qs.pop_b, count, remaining);
    if (bits > 1) {
        read_vec(in, qs.f_rescale_ex, count, remaining);
        read_vec(in, qs.f_error_ex, count, remaining);
        read_vec(in, qs.sum_c, count, remaining);
    }

    std::vector<float> raw;
    if (has_raw) {
        std::uint64_t raw_cnt = 0;
        if (!checked_mul(count, dim, raw_cnt)) {
            throw std::runtime_error("overflow in raw vector size");
        }
        read_vec(in, raw, raw_cnt, remaining);
    }

    std::uint64_t l0_cnt = 0;
    if (!checked_mul(count, stride0, l0_cnt)) {
        throw std::runtime_error("overflow in layer-0 link buffer");
    }
    std::vector<std::uint32_t> level0_links;
    read_vec(in, level0_links, l0_cnt, remaining);
    for (std::uint64_t i = 0; i < count; ++i) {
        const std::uint32_t* row = level0_links.data() + static_cast<std::size_t>(i * stride0);
        if (row[0] > m * 2ULL) {
            throw std::runtime_error("invalid layer-0 degree in index");
        }
        for (std::uint32_t j = 0; j < row[0]; ++j) {
            if (row[1 + j] >= count) {
                throw std::runtime_error("layer-0 neighbor id out of bounds");
            }
        }
    }

    std::vector<int> levels(static_cast<std::size_t>(count), 0);
    std::vector<std::vector<std::vector<std::uint32_t>>> upper(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < count; ++i) {
        const std::int32_t lvl = read_pod<std::int32_t>(in, remaining);
        if (lvl < 0 || lvl > max_level) {
            throw std::runtime_error("invalid node level in index");
        }
        levels[i] = lvl;
        upper[i].resize(static_cast<std::size_t>(lvl));
        for (int lc = 1; lc <= lvl; ++lc) {
            const std::uint32_t deg = read_pod<std::uint32_t>(in, remaining);
            if (deg > m) {
                throw std::runtime_error("invalid upper-layer degree in index");
            }
            auto& adj = upper[i][static_cast<std::size_t>(lc - 1)];
            read_vec(in, adj, deg, remaining);
            for (std::uint32_t nb : adj) {
                if (nb >= count) {
                    throw std::runtime_error("neighbor id out of bounds in index");
                }
            }
        }
    }

    if (remaining != 0) {
        throw std::runtime_error("unexpected trailing bytes in index file");
    }

    RaBitQuantizer quantizer;
    quantizer.set_encoded_state(std::move(qs));

    HNSWParams params;
    params.m = static_cast<std::size_t>(m);
    params.ef_construction = static_cast<std::size_t>(efc);
    params.ef_search = static_cast<std::size_t>(efs);
    params.seed = seed;
    params.keep_raw = (has_raw != 0);
    params.bits = bits;
    params.metric = static_cast<Metric>(metric);
    params.rotation = static_cast<RotationType>(rot_type);

    HNSWIndex idx;
    idx.restore_state(static_cast<std::size_t>(dim), params, std::move(quantizer),
                      std::move(raw), max_level, entry_point, std::move(levels),
                      std::move(level0_links), std::move(upper));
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
    in.seekg(0, std::ios::end);
    const std::streamoff end_pos = in.tellg();
    if (end_pos < 8) {
        throw std::runtime_error("invalid fbin header");
    }
    const std::uint64_t file_size = static_cast<std::uint64_t>(end_pos);
    in.seekg(0, std::ios::beg);

    std::uint32_t n = 0;
    std::uint32_t d = 0;
    in.read(reinterpret_cast<char*>(&n), sizeof(n));
    in.read(reinterpret_cast<char*>(&d), sizeof(d));
    if (!in || d == 0) {
        throw std::runtime_error("invalid fbin header");
    }
    std::uint64_t elem_count = 0;
    std::uint64_t bytes = 0;
    if (!checked_mul(n, d, elem_count) || !checked_mul(elem_count, sizeof(float), bytes) ||
        bytes > file_size - 8) {
        throw std::runtime_error("truncated or overflowing fbin payload");
    }
    VectorDataset ds;
    ds.count = n;
    ds.dim = d;
    ds.data.resize(static_cast<std::size_t>(elem_count));
    if (bytes > 0) {
        in.read(reinterpret_cast<char*>(ds.data.data()), static_cast<std::streamsize>(bytes));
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
