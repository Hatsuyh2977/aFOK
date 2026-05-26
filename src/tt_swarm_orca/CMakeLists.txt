cmake_minimum_required(VERSION 3.8)
project(tt_swarm_orca)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
add_compile_options(-Wall -Wextra -Wno-unused-parameter)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tt_swarm_rvo2 REQUIRED)

add_executable(orca_swarm_controller src/orca_swarm_controller.cpp)
ament_target_dependencies(orca_swarm_controller
  rclcpp geometry_msgs nav_msgs std_msgs tf2 tt_swarm_rvo2)

install(TARGETS orca_swarm_controller DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

ament_package()
