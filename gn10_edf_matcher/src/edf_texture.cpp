#include "edf_texture.hpp"

#include <iostream>
#include <limits>
#include <utility>

namespace gn10::edf_matcher {

EdfTexture::~EdfTexture()
{
    release();
}

EdfTexture::EdfTexture(EdfTexture&& other) noexcept
    : array_(std::exchange(other.array_, nullptr)),
      tex_(std::exchange(other.tex_, 0)),
      metadata_(std::exchange(other.metadata_, {})),
      vram_bytes_(std::exchange(other.vram_bytes_, 0))
{
}

EdfTexture& EdfTexture::operator=(EdfTexture&& other) noexcept
{
    if (this != &other) {
        release();
        array_      = std::exchange(other.array_, nullptr);
        tex_        = std::exchange(other.tex_, 0);
        metadata_   = std::exchange(other.metadata_, {});
        vram_bytes_ = std::exchange(other.vram_bytes_, 0);
    }
    return *this;
}

void EdfTexture::release() noexcept
{
    if (tex_) {
        cudaDestroyTextureObject(tex_);
        tex_ = 0;
    }
    if (array_) {
        cudaFreeArray(array_);
        array_ = nullptr;
    }
    vram_bytes_ = 0;
    metadata_   = {};
}

bool EdfTexture::upload(const EdfMetadata& metadata, const std::uint8_t* data, std::size_t count)
{
    release();
    if (!data || count == 0 || metadata.size_x <= 0 || metadata.size_y <= 0 ||
        metadata.size_z <= 0 || metadata.resolution <= 0.0f || metadata.max_dist <= 0.0f) {
        return false;
    }

    const std::size_t sx = static_cast<std::size_t>(metadata.size_x);
    const std::size_t sy = static_cast<std::size_t>(metadata.size_y);
    const std::size_t sz = static_cast<std::size_t>(metadata.size_z);
    if (sx > std::numeric_limits<std::size_t>::max() / sy) return false;
    const std::size_t sxy = sx * sy;
    if (sxy > std::numeric_limits<std::size_t>::max() / sz) return false;
    if (count != sxy * sz) return false;

    const cudaExtent extent    = make_cudaExtent(sx, sy, sz);
    cudaChannelFormatDesc desc = cudaCreateChannelDesc<std::uint8_t>();
    cudaError_t err            = cudaMalloc3DArray(&array_, &desc, extent);
    if (err != cudaSuccess) {
        std::cerr << "[EdfTexture] cudaMalloc3DArray failed: " << cudaGetErrorString(err) << "\n";
        return false;
    }

    cudaMemcpy3DParms copy_params{};
    copy_params.dstArray = array_;
    copy_params.extent   = extent;
    copy_params.kind     = cudaMemcpyHostToDevice;
    copy_params.srcPtr =
        make_cudaPitchedPtr(const_cast<std::uint8_t*>(data), sx * sizeof(std::uint8_t), sx, sy);
    err = cudaMemcpy3D(&copy_params);
    if (err != cudaSuccess) {
        std::cerr << "[EdfTexture] cudaMemcpy3D failed: " << cudaGetErrorString(err) << "\n";
        release();
        return false;
    }

    cudaResourceDesc res_desc{};
    res_desc.resType         = cudaResourceTypeArray;
    res_desc.res.array.array = array_;

    cudaTextureDesc tex_desc{};
    tex_desc.addressMode[0]   = cudaAddressModeBorder;
    tex_desc.addressMode[1]   = cudaAddressModeBorder;
    tex_desc.addressMode[2]   = cudaAddressModeBorder;
    tex_desc.borderColor[0]   = 1.0f;
    tex_desc.borderColor[1]   = 1.0f;
    tex_desc.borderColor[2]   = 1.0f;
    tex_desc.borderColor[3]   = 1.0f;
    tex_desc.filterMode       = cudaFilterModeLinear;         // Trilinear interpolation
    tex_desc.readMode         = cudaReadModeNormalizedFloat;  // 0.0 - 1.0 normalized
    tex_desc.normalizedCoords = 0;

    err = cudaCreateTextureObject(&tex_, &res_desc, &tex_desc, nullptr);
    if (err != cudaSuccess) {
        std::cerr << "[EdfTexture] cudaCreateTextureObject failed: " << cudaGetErrorString(err)
                  << "\n";
        release();
        return false;
    }

    metadata_   = metadata;
    vram_bytes_ = count;
    return true;
}

}  // namespace gn10::edf_matcher