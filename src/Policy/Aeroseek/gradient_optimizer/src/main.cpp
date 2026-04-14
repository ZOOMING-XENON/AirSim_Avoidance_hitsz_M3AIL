#include <ros/ros.h>
#include "gradient_optimizer/traj_optimization_bridge.h"
#include <pcl_conversions/pcl_conversions.h>
#include <sensor_msgs/PointCloud2.h>





int main(int argc, char **argv)
{
    ros::init(argc, argv, "traj_optimization_node");
    ros::NodeHandle nh("~");
    ros::Publisher esdf_pub = nh.advertise<visualization_msgs::Marker>("esdf_marker", 1);
    ros::Publisher cloud_pub = nh.advertise<sensor_msgs::PointCloud2>("esdf_colored", 1);
    std::string ply_file = "/mnt/c/Users/HITSZ/Desktop/Airsim_Datasets/Datasets/3/0.ply";
    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>);
    pcl::io::loadPLYFile<pcl::PointXYZ>(ply_file, *cloud);
    Eigen::Vector3d map_boundary_min, map_boundary_max;
    std::shared_ptr<sdf_tools::SignedDistanceField> esdf_map = SdfConstruction(cloud, map_boundary_min, map_boundary_max, 0.5);
    
    pcl::PointCloud<pcl::PointXYZI>::Ptr sdf_cloud(new pcl::PointCloud<pcl::PointXYZI>);

    // 2. 从 ESDF 导出可视化点云
    esdf_map->DisplayPCL(*sdf_cloud, 4.0F);
    pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored(new pcl::PointCloud<pcl::PointXYZRGB>);
    // ROS_INFO("Exported ESDF visualization cloud, size = %zu points", sdf_cloud->size());


    sensor_msgs::PointCloud2 ros_cloud;
    pcl::toROSMsg(*sdf_cloud, ros_cloud);
    ros_cloud.header.frame_id = "map";

    ros::Rate loop_rate(1);  // 每秒发布 1 次
    while (ros::ok())
    {
        ros_cloud.header.stamp = ros::Time::now();
        cloud_pub.publish(ros_cloud);
        ros::spinOnce();
        loop_rate.sleep();
    }
    // // 3. 保存为 PCD 文件
    // pcl::io::savePCDFileBinary("esdf_cloud.pcd", *sdf_cloud);

    // // 或保存为 PLY 文件
    // pcl::io::savePLYFileBinary("esdf_cloud.ply", *sdf_cloud);

    // ROS_INFO("Saved ESDF cloud to esdf_cloud.pcd / esdf_cloud.ply");

    return 0;
}
