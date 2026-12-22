#include "gn10_edf_matcher/edf_map.hpp"

#include "edf_io.hpp"
#include "edf_texture.hpp"

namespace gn10::edf_matcher {

struct EdfMap::Impl {
    std::vector<EdfTexture> levels;
};

}  // namespace gn10::edf_matcher