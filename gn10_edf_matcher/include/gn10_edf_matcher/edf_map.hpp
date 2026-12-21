#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "gn10_edf_matcher/types.hpp"

namespace gn10::edf_matcher {

class EdfMatcher;

class EdfMap
{
public:
    EdfMap();
    ~EdfMap();

    EdfMap(const EdfMap&)            = delete;
    EdfMap& operator=(const EdfMap&) = delete;
    EdfMap(EdfMap&&) noexcept;
    EdfMap& operator=(EdfMap&&) noexcept;

private:
    friend class EdfMatcher;  // For cudaTextureObject_t via impl_
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gn10::edf_matcher