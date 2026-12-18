cmake_minimum_required(VERSION 3.18)
project(gn10_motion_prior VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(motion_prior STATIC
  src/motion_prior.cpp
  src/scan_buffer.cpp
)

target_include_directories(motion_prior PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  target_compile_options(motion_prior PRIVATE -O3 -Wall -Wextra -Wpedantic)
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(GTest REQUIRED)
  add_executable(test_motion_prior
    tests/test_predict.cpp
    tests/test_imu_integration.cpp
    tests/test_scan_buffer.cpp
    tests/test_deskew.cpp
  )
  target_link_libraries(test_motion_prior PRIVATE motion_prior GTest::gtest_main)
  include(GoogleTest)
  gtest_discover_tests(test_motion_prior)
endif()