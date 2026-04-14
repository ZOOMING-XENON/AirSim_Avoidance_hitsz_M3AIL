#!/usr/bin/env python3
import rospy
import open3d as o3d
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs import point_cloud2

def crop_point_cloud(pcd, bounds):
    x_min, y_min, z_min, x_max, y_max, z_max = bounds
    points = np.asarray(pcd.points)
    offset = np.array([125.0, -15, 1.4])
    mask = (
        (points[:, 0] >= x_min) & (points[:, 0] <= x_max) &
        (points[:, 1] >= y_min) & (points[:, 1] <= y_max) &
        (points[:, 2] >= z_min) & (points[:, 2] <= z_max)
    )
    cropped = points[mask]
    cropped = cropped + offset
    return cropped

def publish_point_cloud(points, pub, frame_id="world_ros"):
    header = rospy.Header()
    header.stamp = rospy.Time.now()
    header.frame_id = frame_id

    fields = [
        PointField('x', 0,  PointField.FLOAT32, 1),
        PointField('y', 4,  PointField.FLOAT32, 1),
        PointField('z', 8,  PointField.FLOAT32, 1),
    ]

    pc2 = point_cloud2.create_cloud(header, fields, points)
    pub.publish(pc2)

# rosbag record /airsim_node/drone_1/odom_path
# /mnt/c/Users/HITSZ/Desktop/scans.pcd
# rosbag play yopo.bag /airsim_node/drone_1/odom_path:=/yopo

if __name__ == "__main__":
    rospy.init_node("cropped_pointcloud_publisher")

    # 配置
    file_path = rospy.get_param("~file_path", "/mnt/c/Users/HITSZ/Desktop/Airsim_Datasets/world_ros_refine.ply_0.2.ply")
    # bounds = rospy.get_param("~bounds", [-125, -15, -2, 0, 45, 4])  # [xmin, ymin, zmin, xmax, ymax, zmax]
    bounds = rospy.get_param("~bounds", [-10, 0, -2, 10, 20, 3])  # [xmin, ymin, zmin, xmax, ymax, zmax]

    # 读点云文件
    pcd = o3d.io.read_point_cloud(file_path)
    cropped_points = crop_point_cloud(pcd, bounds)

    pub = rospy.Publisher("/cropped_pointcloud", PointCloud2, queue_size=1, latch=True)

    rospy.loginfo("Publishing cropped point cloud with %d points", len(cropped_points))

    rate = rospy.Rate(0.5)  # 每2秒发一次，或改成1只发一次
    while not rospy.is_shutdown():
        publish_point_cloud(cropped_points, pub, frame_id="world_ros")
        rate.sleep()
