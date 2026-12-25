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

find_package(CUDAToolkit REQUIRED)

add_library(edf_matcher SHARED
  src/edf_io.cpp
  src/edf_builder.cu
  src/edf_map.cpp
  src/edf_texture.cpp
  src/cloud_preprocessor.cu
  src/grid_evaluator.cu
  src/edf_matcher.cpp
  src/local_tracker.cpp
  src/global_searcher.cpp
)

target_include_directories(edf_matcher
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(edf_matcher PRIVATE CUDA::cudart)

target_compile_options(edf_matcher PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wpedantic>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=-Wno-pedantic>
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS edf_matcher
  EXPORT gn10_edf_matcherTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(EXPORT gn10_edf_matcherTargets
  FILE gn10_edf_matcherTargets.cmake
  NAMESPACE gn10_edf_matcher::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gn10_edf_matcher
)

configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/gn10_edf_matcherConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/gn10_edf_matcherConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gn10_edf_matcher
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/gn10_edf_matcherConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/gn10_edf_matcherConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/gn10_edf_matcherConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gn10_edf_matcher
)

include(CTest)
if(BUILD_TESTING)
  find_package(GTest REQUIRED)
  add_executable(test_edf_matcher
    tests/test_edf_builder.cpp
    tests/test_cloud_preprocessor.cpp
  )
  target_include_directories(test_edf_matcher PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(test_edf_matcher PRIVATE edf_matcher GTest::gtest_main CUDA::cudart)
  include(GoogleTest)
  gtest_discover_tests(test_edf_matcher)
endif()