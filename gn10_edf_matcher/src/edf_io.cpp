#include "edf_io.hpp"

#include <cstring>
#include <fstream>
#include <string>

namespace gn10::edf_matcher {

namespace {
constexpr char kEdf8Magic[4] = {'E', 'D', 'F', '8'};
}

bool isEdfUint8File(const std::string& path)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    char magic[4] = {};
    ifs.read(magic, 4);
    return ifs.good() && std::memcmp(magic, kEdf8Magic, 4) == 0;
}

bool loadEdfUint8Binary(const std::string& path, EdfUint8Volume& out)
{
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) return false;
    char magic[4] = {};
    ifs.read(magic, 4);
    if (!ifs.good() || std::memcmp(magic, kEdf8Magic, 4) != 0) return false;
    ifs.read(reinterpret_cast<char*>(&out.header), sizeof(EdfMetadata));
    if (!ifs.good() || out.header.size_x <= 0 || out.header.size_y <= 0 || out.header.size_z <= 0 ||
        out.header.resolution <= 0.0f || out.header.max_dist <= 0.0f) {
        return false;
    }
    const size_t total = static_cast<size_t>(out.header.size_x) *
                         static_cast<size_t>(out.header.size_y) *
                         static_cast<size_t>(out.header.size_z);
    out.data.resize(total);
    ifs.read(reinterpret_cast<char*>(out.data.data()), static_cast<std::streamsize>(total));
    return ifs.gcount() == static_cast<std::streamsize>(total);
}

bool saveEdfUint8Binary(const std::string& path, const EdfUint8Volume& volume)
{
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(kEdf8Magic, 4);
    ofs.write(reinterpret_cast<const char*>(&volume.header), sizeof(EdfMetadata));
    ofs.write(
        reinterpret_cast<const char*>(volume.data.data()),
        static_cast<std::streamsize>(volume.data.size())
    );
    return ofs.good();
}

}  // namespace gn10::edf_matcher