cmake_minimum_required(VERSION 3.18)
project(gn10_edf_localization VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# find dependencies
find_package(ament_cmake REQUIRED)
find_package(gn10_edf_matcher REQUIRED)
find_package(gn10_motion_prior REQUIRED)

find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_srvs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

add_library(localization_component SHARED
  src/localization_node.cpp
)

target_include_directories(localization_component PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

target_link_libraries(localization_component
  gn10_motion_prior::motion_prior
  gn10_edf_matcher::edf_matcher
)

ament_target_dependencies(localization_component
  rclcpp
  rclcpp_components
  sensor_msgs
  geometry_msgs
  std_srvs
  tf2
  tf2_ros
)

rclcpp_components_register_nodes(localization_component
  "gn10::edf_localization::LocalizationNode"
)

add_executable(localization_node
  src/main.cpp
)

target_link_libraries(localization_node localization_component)

install(TARGETS localization_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(TARGETS localization_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/ 
  DESTINATION include
)

install(DIRECTORY config launch
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
