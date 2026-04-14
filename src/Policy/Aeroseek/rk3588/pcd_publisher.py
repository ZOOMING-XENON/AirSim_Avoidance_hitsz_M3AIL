#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
import numpy as np
import open3d as o3d
from std_msgs.msg import Header
from sensor_msgs.msg import PointCloud2
import sensor_msgs.point_cloud2 as pc2

class PCDPublisher:
    def __init__(self):
        rospy.init_node("pcd_publisher", anonymous=True)

        # 参数
        self.pcd_file = "/mnt/c/Users/HITSZ/Desktop/22.pcd"
        self.frame_id = "world_ros"
        self.voxel_size = 0.15 # m
        self.offset = np.array([0.0, 0.0, 0])

        # Publisher
        self.cloud_pub = rospy.Publisher("cropped_cloud", PointCloud2, queue_size=1)

        # 处理点云
        self.ros_cloud = self.process_pointcloud()

    def process_pointcloud(self):
        # 读取 PCD
        pcd = o3d.io.read_point_cloud(self.pcd_file)
        points = np.asarray(pcd.points)

        # 打印原始点云范围
        x_min, y_min, z_min = points.min(axis=0)
        x_max, y_max, z_max = points.max(axis=0)
        rospy.loginfo("Raw PointCloud range:")
        rospy.loginfo("x: [%.2f, %.2f]" % (x_min, x_max))
        rospy.loginfo("y: [%.2f, %.2f]" % (y_min, y_max))
        rospy.loginfo("z: [%.2f, %.2f]" % (z_min, z_max))
        rospy.loginfo("Original point count: %d" % points.shape[0])

        # ===== 1. 体素降采样 =====
        # pcd = pcd.voxel_down_sample(voxel_size=self.voxel_size)
        points = np.asarray(pcd.points)
        rospy.loginfo("Downsampled point count: %d" % points.shape[0])

        x_range = [-8, 8]
        y_range = [-8, 8]
        z_range = [-2, 3]
        # ===== 2. 裁剪范围 =====
        mask = (
            (points[:, 0] >= x_range[0]) & (points[:, 0] <= x_range[1]) &
            (points[:, 1] >= y_range[0]) & (points[:, 1] <= y_range[1]) &
            (points[:, 2] >= z_range[0]) & (points[:, 2] <= z_range[1])
        )
        points = points[mask]

        # ===== 3. 偏移 =====
        points = points + self.offset

        # 转 ROS 点云
        header = Header()
        header.frame_id = self.frame_id
        ros_cloud = pc2.create_cloud_xyz32(header, points)
        return ros_cloud

    def run(self):
        rate = rospy.Rate(1)  # 1Hz
        while not rospy.is_shutdown():
            self.ros_cloud.header.stamp = rospy.Time.now()
            self.cloud_pub.publish(self.ros_cloud)
            rate.sleep()

if __name__ == "__main__":
    try:
        node = PCDPublisher()
        node.run()
    except rospy.ROSInterruptException:
        pass
