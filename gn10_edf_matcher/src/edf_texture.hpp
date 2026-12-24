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

    /**
     * @brief Upload an EDF volume to GPU 3D array and create a linear-filtered texture
     * object.
     * @param metadata Grid dimensions, origin, resolution, and max distance.
     * @param data Pointer to X-major uint8 voxel data (size_x * size_y * size_z elements).
     * @param count Number of elements in data (must match size_x * size_y * size_z).
     * @return true on success; false on invalid input or CUDA error (resources are released).
     */
    bool upload(const EdfMetadata& metadata, const std::uint8_t* data, std::size_t count);

    /**
     * @brief Destroy the CUDA texture object and free the underlying 3D array.
     */
    void release() noexcept;

    bool valid() const noexcept
    {
        return tex_ != 0;
    }

    /**
     * @brief Return the underlying CUDA texture object handle for tex3D<float>() queries.
     * @return Valid cudaTextureObject_t, or 0 if not uploaded.
     */
    cudaTextureObject_t textureObject() const noexcept
    {
        return tex_;
    }

    /**
     * @brief Return the grid metadata associated with this uploaded texture.
     * @return Reference to EdfMetadata.
     */
    const EdfMetadata& metadata() const noexcept
    {
        return metadata_;
    }

    /**
     * @brief Return GPU 3D-array memory size in bytes.
     * @return Allocated voxel byte count (0 if empty).
     */
    std::size_t vramBytes() const noexcept
    {
        return vram_bytes_;
    }

private:
    cudaArray_t array_{nullptr};
    cudaTextureObject_t tex_{0};
    EdfMetadata metadata_{};
    std::size_t vram_bytes_{0};
};

}  // namespace gn10::edf_matcher