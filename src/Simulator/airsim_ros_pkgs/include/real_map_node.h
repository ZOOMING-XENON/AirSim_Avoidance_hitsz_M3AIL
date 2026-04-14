#ifndef __REAL_MAP_NODE_H
#define __REAL_MAP_NODE_H

#include "ros/ros.h"
#include <tf2_ros/transform_listener.h>
#include <tf2_eigen/tf2_eigen.h>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <pcl_ros/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/common/transforms.h>

#include <sensor_msgs/Image.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/PointCloud2.h>
#include <nav_msgs/Odometry.h>

#include "iostream"
#include "string"

class RealMap
{
public:
    RealMap(const ros::NodeHandle &nh);
    ~RealMap() {};
    void real_depth_cb(const sensor_msgs::ImageConstPtr &depth_msg,
                       const nav_msgs::OdometryConstPtr &odom_msg);

private:
    double min_depth;
    double max_depth;
    ros::NodeHandle nh_;
    std::string odom_topic_;
    std::string depth_topic_;

    message_filters::Subscriber<nav_msgs::Odometry> odom_sub_;
    message_filters::Subscriber<sensor_msgs::Image> depth_sub_;

    typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::Image, nav_msgs::Odometry> _SyncPolicy;
    typedef message_filters::Synchronizer<_SyncPolicy> Sync;
    boost::shared_ptr<Sync> sync_;

    ros::Publisher depth_cloud_pub_;

    double fx_, fy_, cx_, cy_;
};

#endif
