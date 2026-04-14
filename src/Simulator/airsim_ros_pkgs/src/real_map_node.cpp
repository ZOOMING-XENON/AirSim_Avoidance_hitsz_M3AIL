#include "real_map_node.h"

RealMap::RealMap(const ros::NodeHandle &nh) : nh_(nh)
{
    nh_.getParam("min_depth", min_depth);
    nh_.getParam("max_depth", max_depth);
    nh_.getParam("odom_topic", odom_topic_);
    nh_.getParam("depth_topic", depth_topic_);
    nh_.getParam("fx", fx_);
    nh_.getParam("fy", fy_);
    nh_.getParam("cx", cx_);
    nh_.getParam("cy", cy_);

    std::string depth_cloud_topic = depth_topic_ + "/pointcloud";
    std::cout << depth_topic_ << std::endl;
    std::cout << depth_cloud_topic << std::endl;

    std::cout << min_depth << "," << max_depth << std::endl;
    odom_sub_.subscribe(nh_, odom_topic_, 1);
    depth_sub_.subscribe(nh_, depth_topic_, 1);

    sync_.reset(new Sync(_SyncPolicy(10), depth_sub_, odom_sub_));
    sync_->setMaxIntervalDuration(ros::Duration(0.2));
    sync_->registerCallback(boost::bind(&RealMap::real_depth_cb, this, _1, _2));

    depth_cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(depth_cloud_topic, 1);
}
void RealMap::real_depth_cb(const sensor_msgs::ImageConstPtr &depth_msg, const nav_msgs::OdometryConstPtr &odom_msg)
{
    cv_bridge::CvImagePtr cv_ptr = cv_bridge::toCvCopy(depth_msg, depth_msg->encoding);
    cv::Mat depth = cv_ptr->image;

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
    cloud->header.frame_id = "world_ros";
    cloud->is_dense = false;
    cloud->points.reserve(cloud->height * cloud->width);
    for (int v = 0; v < depth.rows; ++v)
    {
        for (int u = 0; u < depth.cols; ++u)
        {
            // std::cout << depth.at<float>(v, u) << std::endl;
            float d = depth.at<ushort>(v, u) * 0.001;
            if (std::isnan(d) || d > max_depth || d < min_depth)
                continue;
            pcl::PointXYZ pt;
            pt.x = d;
            pt.y = -(u - cx_) * d / fx_;
            pt.z = -(v - cy_) * d / fy_;
            cloud->points.push_back(pt);
            // std::cout << pt.x << " ," << pt.y << " ," << pt.z << std::endl;
        }
    }
    cloud->height = 1;
    cloud->width = cloud->points.size();
    std::cout << cloud->points.size() << std::endl;
    const auto& P = odom_msg->pose.pose.position;
    const auto& Q = odom_msg->pose.pose.orientation;
    Eigen::Quaterniond q_w_c(Q.w, Q.x, Q.y, Q.z);
    if (q_w_c.norm() == 0) return;
    q_w_c.normalize();

    Eigen::Isometry3d T_w_c = Eigen::Isometry3d::Identity();
    T_w_c.linear() = q_w_c.toRotationMatrix();
    T_w_c.translation() = Eigen::Vector3d(0, 0, 0);

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_world(new pcl::PointCloud<pcl::PointXYZ>());
    pcl::transformPointCloud(*cloud, *cloud_world, T_w_c.cast<float>().matrix());
    cloud_world->header.frame_id = "world_ros";

    sensor_msgs::PointCloud2 output;
    pcl::toROSMsg(*cloud_world, output);
    output.header.stamp = depth_msg->header.stamp;
    depth_cloud_pub_.publish(output);
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "real_map_node");
    ros::NodeHandle nh("~");
    RealMap node(nh);
    ros::spin();
    return 0;
}