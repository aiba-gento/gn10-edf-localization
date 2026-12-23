#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "gn10_edf_matcher/types.hpp"

namespace gn10::edf_matcher {

class EdfMatcher;
class EdfTexture;

class EdfMap
{
public:
    EdfMap();
    ~EdfMap();

    EdfMap(const EdfMap&)            = delete;
    EdfMap& operator=(const EdfMap&) = delete;
    EdfMap(EdfMap&&) noexcept;
    EdfMap& operator=(EdfMap&&) noexcept;

    /**
     * @brief Load a single .edf8 map onto GPU 3D texture memory, replacing any existing map.
     * @param path Path to the .edf8 binary file.
     * @return true if loaded and uploaded to GPU.
     */
    bool load(const std::string& path);

    /**
     * @brief Load a multi-resolution .edf8 pyramid ordered from coarsest (level 0) to finest.
     * @param paths_coarse_to_fine File paths ordered from coarsest (index 0) to finest (index N-1).
     * @return true if all levels loaded in coarse-to-fine resolution order; false on I/O, CUDA,
     *         or ordering failure (all levels are cleared).
     */
    bool loadPyramid(const std::vector<std::string>& paths_coarse_to_fine);

    void clear();

    bool valid() const;
    std::size_t numLevels() const;

    /**
     * @brief Return metadata for the specified pyramid level.
     * @param level Zero-based pyramid index (0 = coarsest, numLevels()-1 = finest).
     * @return Level metadata, or zero-initialized EdfMetadata{} if out of range or not loaded.
     */
    EdfMetadata metadata(std::size_t level) const;

    /**
     * @brief Return total GPU 3D-array VRAM usage across all loaded pyramid levels.
     * @return Total VRAM size in bytes (0 if not loaded).
     */
    std::size_t totalVramBytes() const;

private:
    friend class EdfMatcher;  // For cudaTextureObject_t via impl_
    const std::vector<EdfTexture>& levels() const;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace gn10::edf_matcher