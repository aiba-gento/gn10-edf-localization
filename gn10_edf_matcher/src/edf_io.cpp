#include "edf_io.hpp"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

namespace gn10::edf_matcher {

namespace {

constexpr char kEdf8Magic[4]     = {'E', 'D', 'F', '8'};
constexpr std::size_t kMagicSize = sizeof(kEdf8Magic);

static_assert(
    std::is_trivially_copyable_v<EdfMetadata>,
    "EdfMetadata must be trivially copyable for raw binary I/O."
);

bool computeVolumeSizeBytes(const EdfMetadata& header, std::size_t& out_total)
{
    if (header.size_x <= 0 || header.size_y <= 0 || header.size_z <= 0) {
        return false;
    }
    if (!std::isfinite(header.resolution) || header.resolution <= 0.0f ||
        !std::isfinite(header.max_dist) || header.max_dist <= 0.0f) {
        return false;
    }
    if (!std::isfinite(header.min_x) || !std::isfinite(header.min_y) ||
        !std::isfinite(header.min_z)) {
        return false;
    }

    const std::size_t sx = static_cast<std::size_t>(header.size_x);
    const std::size_t sy = static_cast<std::size_t>(header.size_y);
    const std::size_t sz = static_cast<std::size_t>(header.size_z);
    const std::size_t max_bytes =
        static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max());

    if (sx > max_bytes / sy) return false;
    const std::size_t xy = sx * sy;
    if (xy > max_bytes / sz) return false;

    out_total = xy * sz;
    return true;
}

}  // namespace

bool isEdfUint8File(const std::string& path)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;

    char magic[kMagicSize] = {};
    ifs.read(magic, static_cast<std::streamsize>(kMagicSize));
    return ifs.gcount() == static_cast<std::streamsize>(kMagicSize) &&
           std::memcmp(magic, kEdf8Magic, kMagicSize) == 0;
}

bool loadEdfUint8Binary(const std::string& path, EdfUint8Volume& out)
{
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) return false;

    const std::streampos end_pos        = ifs.tellg();
    constexpr std::size_t kHeaderOffset = kMagicSize + sizeof(EdfMetadata);
    if (end_pos < static_cast<std::streamoff>(kHeaderOffset)) {
        return false;
    }

    const std::size_t file_size = static_cast<std::size_t>(end_pos);
    ifs.seekg(0, std::ios::beg);
    if (!ifs.good()) return false;

    char magic[kMagicSize] = {};
    ifs.read(magic, static_cast<std::streamsize>(kMagicSize));
    if (ifs.gcount() != static_cast<std::streamsize>(kMagicSize) ||
        std::memcmp(magic, kEdf8Magic, kMagicSize) != 0) {
        return false;
    }

    EdfUint8Volume tmp;
    tmp.header = EdfMetadata{};
    ifs.read(
        reinterpret_cast<char*>(&tmp.header), static_cast<std::streamsize>(sizeof(EdfMetadata))
    );
    if (ifs.gcount() != static_cast<std::streamsize>(sizeof(EdfMetadata))) {
        return false;
    }

    std::size_t total = 0;
    if (!computeVolumeSizeBytes(tmp.header, total)) {
        return false;
    }

    // Verify file actually contains enough bytes before allocating memory.
    const std::size_t payload_bytes = file_size - kHeaderOffset;
    if (payload_bytes != total) {
        return false;
    }

    tmp.data.resize(total);
    ifs.read(reinterpret_cast<char*>(tmp.data.data()), static_cast<std::streamsize>(total));
    if (ifs.gcount() != static_cast<std::streamsize>(total) || ifs.bad()) {
        return false;
    }

    out = std::move(tmp);
    return true;
}

bool saveEdfUint8Binary(const std::string& path, const EdfUint8Volume& volume)
{
    std::size_t expected_total = 0;
    if (!computeVolumeSizeBytes(volume.header, expected_total)) {
        return false;
    }
    if (volume.data.size() != expected_total) {
        return false;
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;

    ofs.write(kEdf8Magic, static_cast<std::streamsize>(kMagicSize));
    ofs.write(
        reinterpret_cast<const char*>(&volume.header),
        static_cast<std::streamsize>(sizeof(EdfMetadata))
    );
    ofs.write(
        reinterpret_cast<const char*>(volume.data.data()),
        static_cast<std::streamsize>(volume.data.size())
    );

    ofs.flush();
    const bool write_ok = ofs.good();
    ofs.close();
    return write_ok && !ofs.fail();
}

}  // namespace gn10::edf_matcher