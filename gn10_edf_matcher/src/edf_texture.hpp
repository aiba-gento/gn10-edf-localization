#pragma once

#include <cuda_runtime.h>

#include "gn10_edf_matcher/types.hpp"

namespace gn10::edf_matcher {

class EdfTexture
{
public:
    EdfTexture() = default;
    ~EdfTexture();

    EdfTexture(const EdfTexture&)            = delete;
    EdfTexture& operator=(const EdfTexture&) = delete;
    EdfTexture(EdfTexture&& other) noexcept;
    EdfTexture& operator=(EdfTexture&& other) noexcept;

private:
    cudaArray_t array_{nullptr};
    cudaTextureObject_t tex_{0};
    EdfMetadata header_{};
};

}  // namespace gn10::edf_matcher