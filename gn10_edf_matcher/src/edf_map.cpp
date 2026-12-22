#include "gn10_edf_matcher/edf_map.hpp"

#include <iostream>
#include <utility>

#include "edf_io.hpp"
#include "edf_texture.hpp"

namespace gn10::edf_matcher {

struct EdfMap::Impl {
    std::vector<EdfTexture> levels;
};

EdfMap::EdfMap() : impl_(std::make_unique<Impl>()) {}
EdfMap::~EdfMap()                            = default;
EdfMap::EdfMap(EdfMap&&) noexcept            = default;
EdfMap& EdfMap::operator=(EdfMap&&) noexcept = default;

bool EdfMap::load(const std::string& path)
{
    return loadPyramid(std::vector<std::string>{path});
}

bool EdfMap::loadPyramid(const std::vector<std::string>& paths_coarse_to_fine)
{
    clear();
    if (paths_coarse_to_fine.empty()) {
        return false;
    }

    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }

    impl_->levels.reserve(paths_coarse_to_fine.size());

    for (const auto& path : paths_coarse_to_fine) {
        EdfUint8Volume volume;
        if (!loadEdfUint8Binary(path, volume)) {
            clear();
            return false;
        }

        if (!impl_->levels.empty() &&
            impl_->levels.back().metadata().resolution < volume.header.resolution) {
            std::cerr << "[EdfMap] loadPyramid requires coarse-to-fine resolution order\n";
            clear();
            return false;
        }

        EdfTexture tex;
        if (!tex.upload(volume.header, volume.data.data(), volume.data.size())) {
            clear();
            return false;
        }

        impl_->levels.push_back(std::move(tex));
    }
    return true;
}

void EdfMap::clear()
{
    if (impl_) {
        impl_->levels.clear();
    }
}

bool EdfMap::valid() const
{
    return impl_ && !impl_->levels.empty();
}

std::size_t EdfMap::numLevels() const
{
    if (impl_) {
        return impl_->levels.size();
    }
    return 0;
}

EdfMetadata EdfMap::metadata(std::size_t level) const
{
    if (!impl_ || level >= impl_->levels.size()) {
        return EdfMetadata{};
    }
    return impl_->levels[level].metadata();
}

std::size_t EdfMap::totalVramBytes() const
{
    std::size_t sum = 0;
    if (impl_) {
        for (const auto& level : impl_->levels) {
            sum += level.vramBytes();
        }
    }
    return sum;
}

const std::vector<EdfTexture>& EdfMap::levels() const
{
    static const std::vector<EdfTexture> kEmpty;
    if (impl_) {
        return impl_->levels;
    }
    return kEmpty;
}

}  // namespace gn10::edf_matcher