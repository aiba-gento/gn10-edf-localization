cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
 set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(gn10_edf_matcher VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON) # for shared libraries (composable nodes)

# gn10_edf_matcher
find_package(CUDAToolkit REQUIRED)

add_library(matcher STATIC
  src/edf_io.cpp
  src/matcher/edf_matcher.cpp
  src/cuda/edf_builder.cu
)

target_include_directories(matcher PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(matcher PRIVATE CUDA::cudart)

target_compile_options(matcher PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=-Wno-pedantic>
)

ament_package()
