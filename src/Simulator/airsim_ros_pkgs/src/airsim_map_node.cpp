#include "airsim_map_node.h"

AirsimMap::AirsimMap(const ros::NodeHandle &nh) : nh_(nh), tf_listener_(tf_buffer_)
{
    nh_.getParam("max_depth", max_depth);
    nh_.getParam("depth_topic", depth_topic_);
    std::string camera_info_topic = depth_topic_ + "/camera_info";
    std::string depth_cloud_topic = depth_topic_ + "/pointcloud";
    std::cout << depth_topic_ << std::endl;
    std::cout << camera_info_topic << std::endl;
    depth_sub_.subscribe(nh_, depth_topic_, 1);
    depth_info_sub_.subscribe(nh_, camera_info_topic, 1);

    sync_.reset(new Sync(depth_info_SyncPolicy(10), depth_sub_, depth_info_sub_));
    sync_->setMaxIntervalDuration(ros::Duration(0.2));
    sync_->registerCallback(boost::bind(&AirsimMap::airsim_depth_cb, this, _1, _2));

    depth_cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(depth_cloud_topic, 1);
}
void AirsimMap::airsim_depth_cb(const sensor_msgs::ImageConstPtr &depth_msg,
                                const sensor_msgs::CameraInfoConstPtr &info_msg)
{
    cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(depth_msg, depth_msg->encoding);
    cv::Mat depth = cv_ptr->image;

    ros::Time t1, t2;
    t1 = ros::Time::now();

    float fy = info_msg->K[0];
    float fz = info_msg->K[4];
    float cy = info_msg->K[2];
    float cz = info_msg->K[5];

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
    cloud->header.frame_id = depth_msg->header.frame_id;
    cloud->is_dense = false;
    cloud->points.reserve(cloud->height * cloud->width);
    for (int v = 0; v < depth.rows; ++v)
    {
        for (int u = 0; u < depth.cols; ++u)
        {
            float d = depth.at<float>(v, u);
            if (std::isnan(d) || d > max_depth)
                continue;
            pcl::PointXYZ pt;
            pt.x = d;
            pt.y = (u - cy) * d / fy;
            pt.z = (v - cz) * d / fz;
            cloud->points.push_back(pt);
        }
    }
    cloud->height = 1;
    cloud->width = cloud->points.size();
    geometry_msgs::TransformStamped tf_cam_to_world;
    try
    {
        tf_cam_to_world = tf_buffer_.lookupTransform("world_ros", depth_msg->header.frame_id, ros::Time(0), ros::Duration(0.1));
    }
    catch (tf2::TransformException &ex)
    {
        ROS_WARN("Transform error: %s", ex.what());
        return;
    }

    Eigen::Affine3d tf_eigen = tf2::transformToEigen(tf_cam_to_world);
    pcl::transformPointCloud(*cloud, *cloud, tf_eigen);
    cloud->header.frame_id = "world_ros";

    sensor_msgs::PointCloud2 output;
    pcl::toROSMsg(*cloud, output);
    output.header.stamp = depth_msg->header.stamp;
    depth_cloud_pub_.publish(output);
    
    t2 = ros::Time::now(); 
    ROS_INFO("point cloud size: %d, time: %.3f ms", (int)cloud->points.size(), (t2 - t1).toSec() * 1000);
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "airsim_map_node");
    ros::NodeHandle nh("~");
    AirsimMap node(nh);
    ros::spin();
    return 0;
}