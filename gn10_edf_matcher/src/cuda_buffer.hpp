#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <limits>
#include <utility>

namespace gn10::edf_matcher {

struct DeviceAllocator {
    static cudaError_t allocate(void** ptr, std::size_t bytes) noexcept
    {
        return cudaMalloc(ptr, bytes);
    }
    static void deallocate(void* ptr) noexcept
    {
        cudaFree(ptr);
    }
};

struct PinnedHostAllocator {
    static cudaError_t allocate(void** ptr, std::size_t bytes) noexcept
    {
        return cudaMallocHost(ptr, bytes);
    }
    static void deallocate(void* ptr) noexcept
    {
        cudaFreeHost(ptr);
    }
};

/**
 * @brief Move-only RAII wrapper for CUDA device or pinned-host memory.
 *
 * Unlike thrust::device_vector, allocate()/reserve() perform zero-overhead raw allocation
 * without launching a fill kernel or pulling heavy Thrust templates into compile time.
 */
template <typename T, typename Allocator>
class CudaBuffer
{
public:
    CudaBuffer() = default;
    ~CudaBuffer()
    {
        release();
    }

    CudaBuffer(const CudaBuffer&)            = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    CudaBuffer(CudaBuffer&& other) noexcept
        : ptr_(std::exchange(other.ptr_, nullptr)), capacity_(std::exchange(other.capacity_, 0))
    {
    }

    CudaBuffer& operator=(CudaBuffer&& other) noexcept
    {
        if (this != &other) {
            release();
            ptr_      = std::exchange(other.ptr_, nullptr);
            capacity_ = std::exchange(other.capacity_, 0);
        }
        return *this;
    }

    bool allocate(std::size_t count) noexcept
    {
        if (count == 0) {
            release();
            return true;
        }
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            return false;
        }
        void* raw_ptr = nullptr;
        if (Allocator::allocate(&raw_ptr, count * sizeof(T)) != cudaSuccess) {
            return false;
        }
        release();
        ptr_      = static_cast<T*>(raw_ptr);
        capacity_ = count;
        return true;
    }

    bool reserve(std::size_t required_count) noexcept
    {
        if (required_count <= capacity_) return true;
        return allocate(required_count);
    }

    void release() noexcept
    {
        if (ptr_) {
            Allocator::deallocate(ptr_);
            ptr_ = nullptr;
        }
        capacity_ = 0;
    }

    T* data() noexcept
    {
        return ptr_;
    }
    const T* data() const noexcept
    {
        return ptr_;
    }
    std::size_t capacity() const noexcept
    {
        return capacity_;
    }
    bool empty() const noexcept
    {
        return ptr_ == nullptr;
    }

private:
    T* ptr_{nullptr};
    std::size_t capacity_{0};
};

template <typename T>
using DeviceBuffer = CudaBuffer<T, DeviceAllocator>;

template <typename T>
using PinnedHostBuffer = CudaBuffer<T, PinnedHostAllocator>;

}  // namespace gn10::edf_matcher
