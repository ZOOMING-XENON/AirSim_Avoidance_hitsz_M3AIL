cmake_minimum_required(VERSION 3.0.2)
project(pointcloud_rebuild)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  sensor_msgs
  std_msgs
  geometry_msgs
  nav_msgs
  pcl_conversions
  pcl_ros
)

catkin_package(
  CATKIN_DEPENDS
    roscpp
    rospy
    sensor_msgs
    std_msgs
    geometry_msgs
    nav_msgs
    pcl_conversions
    pcl_ros
)

include_directories(
  ${catkin_INCLUDE_DIRS}
)

# Python nodes
catkin_install_python(PROGRAMS
  scripts/pointcloud_fusion.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
