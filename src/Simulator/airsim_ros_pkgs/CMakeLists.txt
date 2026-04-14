cmake_minimum_required(VERSION 3.0.2)
project(airsim_ros_pkgs)

set(CMAKE_BUILD_TYPE "Release")
add_compile_options(-std=c++14)

set(AIRSIM_ROOT ${PROJECT_SOURCE_DIR}/../../AirsimLib)

add_subdirectory("${AIRSIM_ROOT}/cmake/rpclib_wrapper" rpclib_wrapper)
add_subdirectory("${AIRSIM_ROOT}/cmake/AirLib" AirLib)
add_subdirectory("${AIRSIM_ROOT}/cmake/MavLinkCom" MavLinkCom)

## Find catkin macros and libraries
## if COMPONENTS list like find_package(catkin REQUIRED COMPONENTS xyz)
## is used, also find other catkin packages
find_package(Boost REQUIRED)
find_package(OpenCV REQUIRED)
find_package(PCL REQUIRED)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  message_generation
  geometry_msgs
  sensor_msgs
  image_transport
  cv_bridge
  tf2
  tf2_ros
  std_srvs
  mavros_msgs
)

add_message_files(
  FILES
  TrajMetric.msg
  GimbalAngleEulerCmd.msg
  GimbalAngleQuatCmd.msg
  GPSYaw.msg
  VelCmd.msg
  VelCmdGroup.msg
  CarControls.msg
  CarState.msg
  Altimeter.msg
  Environment.msg
)

add_service_files(
  FILES
  SetGPSPosition.srv
  Takeoff.srv
  TakeoffGroup.srv
  Land.srv
  LandGroup.srv
  Reset.srv
  SetLocalPosition.srv
)

generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
  geographic_msgs
)

catkin_package(
  INCLUDE_DIRS include
  # LIBRARIES airsim_ros
  CATKIN_DEPENDS message_runtime roscpp std_msgs # nodelet 
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${AIRSIM_ROOT}/AirLib/deps/eigen3
  ${AIRSIM_ROOT}/AirLib/include
  ${RPC_LIB_INCLUDES}
  ${AIRSIM_ROOT}/MavLinkCom/include
  ${AIRSIM_ROOT}/MavLinkCom/common_utils
  ${OpenCV_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS}
)

add_library(airsim_ros_wrapper src/airsim_ros_wrapper.cpp)
add_dependencies(airsim_ros_wrapper ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})
target_link_libraries(airsim_ros_wrapper
    ${catkin_LIBRARIES}
    AirLib
    ${OpenCV_LIBS}
    ${PCL_LIBRARIES}
)

add_executable(airsim_node src/airsim_node.cpp)
target_link_libraries(airsim_node airsim_ros_wrapper ${catkin_LIBRARIES} AirLib)

add_executable(airsim_map_node src/airsim_map_node.cpp)
target_link_libraries(airsim_map_node ${catkin_LIBRARIES})

add_executable(airsim_traj_metric src/airsim_traj_metric.cpp)
target_link_libraries(airsim_traj_metric ${catkin_LIBRARIES})
add_dependencies(airsim_traj_metric ${PROJECT_NAME}_generate_messages_cpp)

add_executable(real_map_node src/real_map_node.cpp)
target_link_libraries(real_map_node ${catkin_LIBRARIES})
