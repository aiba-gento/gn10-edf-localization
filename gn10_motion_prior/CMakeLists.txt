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

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS motion_prior
  EXPORT gn10_motion_priorTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

install(EXPORT gn10_motion_priorTargets
  FILE gn10_motion_priorTargets.cmake
  NAMESPACE gn10_motion_prior::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gn10_motion_prior
)

configure_package_config_file(
  ${CMAKE_CURRENT_SOURCE_DIR}/cmake/gn10_motion_priorConfig.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/gn10_motion_priorConfig.cmake
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gn10_motion_prior
)

write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/gn10_motion_priorConfigVersion.cmake
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)

install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/gn10_motion_priorConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/gn10_motion_priorConfigVersion.cmake
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gn10_motion_prior
)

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