#ifndef __AIRSIM_MAP_NODE_H
#define __AIRSIM_MAP_NODE_H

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

#include "iostream"
#include "string"

class AirsimMap
{
public:
    AirsimMap(const ros::NodeHandle &nh);
    ~AirsimMap() {};
    void airsim_depth_cb(const sensor_msgs::ImageConstPtr &depth_msg,
                         const sensor_msgs::CameraInfoConstPtr &info_msg);

private:
    ros::NodeHandle nh_;
    double max_depth;
    std::string depth_topic_;
    ros::Subscriber sub;
    message_filters::Subscriber<sensor_msgs::Image> depth_sub_;
    message_filters::Subscriber<sensor_msgs::CameraInfo> depth_info_sub_;
    ros::Publisher depth_cloud_pub_;

    typedef message_filters::sync_policies::ApproximateTime<sensor_msgs::Image, sensor_msgs::CameraInfo> depth_info_SyncPolicy;
    typedef message_filters::Synchronizer<depth_info_SyncPolicy> Sync;
    boost::shared_ptr<Sync> sync_;

    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;
};

#endif
