cmake_minimum_required(VERSION 3.0.2)
project(uav_control)

add_compile_options(-std=c++14)

find_package(Eigen3 REQUIRED)
find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  std_srvs
  mavros
  mavros_msgs
  message_generation
  uav_utils
  quadrotor_msgs
)


catkin_package(
#  INCLUDE_DIRS include
#  LIBRARIES controller
#  CATKIN_DEPENDS roscpp rospy std_msgs
#  DEPENDS system_lib
)

include_directories(
  include
  ${EIGEN_INCLUDE_DIRS}
  ${catkin_INCLUDE_DIRS}
)

add_executable(control_node 
  src/control_node.cpp
  src/control_params.cpp
  src/control_input.cpp
  src/control_fsm.cpp
  src/controller.cpp
)
add_dependencies(control_node quadrotor_msgs_generate_messages_cpp)
target_link_libraries(control_node  ${catkin_LIBRARIES})

add_executable(control_test 
  src/control_test.cpp
)
add_dependencies(control_test quadrotor_msgs_generate_messages_cpp)
target_link_libraries(control_test  ${catkin_LIBRARIES})

