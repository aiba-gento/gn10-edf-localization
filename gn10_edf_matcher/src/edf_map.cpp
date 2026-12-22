#include "gn10_edf_matcher/edf_map.hpp"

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

}  // namespace gn10::edf_matcher