cmake_minimum_required(VERSION 3.0.2)
project(gradient_optimizer)

# add_compile_options(-std=c++11)

set(CMAKE_BUILD_TYPE Debug)
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g")

# find PCL
find_package(PCL 1.10 REQUIRED)
message(STATUS "Using system provided PCL.")
message(${PCL_INCLUDE_DIRS})
include_directories(${PCL_INCLUDE_DIRS})
link_directories(${PCL_LIBRARY_DIRS})
add_definitions(${PCL_DEFINITIONS})

# Including dependencies
find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})
include(externals/cmake/yaml.cmake)
include(externals/cmake/pybind11.cmake)

# add_subdirectory(${PROJECT_SOURCE_DIR}/third_party/arc_utilities)
# add_subdirectory(${PROJECT_SOURCE_DIR}/third_party/sdf_tools)

find_package(OpenMP REQUIRED)
find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  sdf_tools
  arc_utilities
)

catkin_package(
#  INCLUDE_DIRS include
#  LIBRARIES gradient_optimizer
  CATKIN_DEPENDS std_msgs sdf_tools
#  DEPENDS system_lib
)

# include_directories(${PROJECT_SOURCE_DIR}/third_party/sdf_tools/include)
# include_directories(${PROJECT_SOURCE_DIR}/third_party/arc_utilities/include)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
)

add_executable(gradient_optimizer_node
  src/main.cpp
  src/gradient_optimizer.cpp
  src/traj_generator.cpp
  src/traj_optimization.cpp
  src/traj_optimization_bridge.cpp
)
target_link_libraries(gradient_optimizer_node
  PRIVATE ${catkin_LIBRARIES}
  PRIVATE ${PCL_LIBRARIES}
  PRIVATE sdf_tools
  PRIVATE yaml-cpp
  
)

pybind11_add_module(traj_opt_bridge MODULE
  src/wrapper/pybind_wrapper.cpp
  src/traj_generator.cpp
  src/gradient_optimizer.cpp
  src/traj_optimization.cpp
  src/traj_optimization_bridge.cpp
)
target_link_libraries(traj_opt_bridge PRIVATE 
  PRIVATE ${PCL_LIBRARIES}
  PRIVATE yaml-cpp 
  PRIVATE sdf_tools
)
set_target_properties(traj_opt_bridge PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CATKIN_DEVEL_PREFIX}/lib/python3/dist-packages
)
if(OpenMP_CXX_FOUND)
    message(STATUS "OpenMP found, enabling support")
    target_link_libraries(traj_opt_bridge        PRIVATE OpenMP::OpenMP_CXX)
    target_link_libraries(gradient_optimizer_node        PRIVATE OpenMP::OpenMP_CXX)
endif()