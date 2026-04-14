import os
import cv2
import yaml
import time
import argparse
import numpy as np
import open3d as o3d
from threading import Lock
from ruamel.yaml import YAML
from cv_bridge import CvBridge
from scipy.spatial.transform import Rotation as R
from tf.transformations import quaternion_from_matrix

import rospy
import tf2_ros
import message_filters
from nav_msgs.msg import Path
from nav_msgs.msg import Odometry
from std_msgs.msg import Header, Bool
from geometry_msgs.msg import PoseStamped
from quadrotor_msgs.msg import PositionCommand
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import PointCloud2, PointField, Image


class callback:
    def __init__(self, img_type: str, extrinsic_file: str):
        self.width = 128
        self.height = 96
        self.img_type = img_type
        self.cvbridge = CvBridge()
        self.extrinsic_file = extrinsic_file
        self.read_extrinsic()
        u16_depth_topic = "/origin_depth"
        extrinsic_topic = "/processed_extrinsic"
        postprocess_odom_topic = "/processed_odom"
        postprocess_depth_topic = "/processed_depth"
        self.depth_publisher = rospy.Publisher(
            postprocess_depth_topic, Image, queue_size=1
        )
        self.odom_publisher = rospy.Publisher(
            postprocess_odom_topic, Odometry, queue_size=1
        )
        if self.img_type == "d435i":
            self.extrinsic_publisher = rospy.Publisher(
                extrinsic_topic, Odometry, queue_size=1
            )
        if self.img_type == "airsim":
            self.depth_u16_publisher = rospy.Publisher(
                u16_depth_topic, Image, queue_size=1
            )

    def depth_odom_callback(self, depth_msg: Image, odom_msg: Odometry):
        min_dis, max_dis = 0.0001, 20.0
        if self.img_type == "airsim":
            scale = 1  # scale the m to m
            depth = self.cvbridge.imgmsg_to_cv2(depth_msg, desired_encoding="32FC1")
            invalid_mask = (depth <= 0) | ~np.isfinite(depth)
            depth_mm = depth * 1000.0
            depth_mm = np.clip(depth_mm, 0, 65534)
            depth_u16 = depth_mm.astype(np.uint16)
            depth_u16[invalid_mask] = 65535
            u16_msg = self.cvbridge.cv2_to_imgmsg(depth_u16, encoding="16UC1")
            u16_msg.header = depth_msg.header
            self.depth_u16_publisher.publish(u16_msg)

        elif self.img_type == "d435i":
            scale = 0.001  # scale the m to m
            depth = self.cvbridge.imgmsg_to_cv2(depth_msg, "16UC1")

        if depth.shape[0] != self.height or depth.shape[1] != self.width:
            depth = cv2.resize(
                depth, (self.width, self.height), interpolation=cv2.INTER_NEAREST
            )
        depth = np.minimum(depth * scale, max_dis) / max_dis
        nan_mask = np.isnan(depth) | (depth < min_dis)
        interpolated_image = cv2.inpaint(
            np.uint8(depth * 255), np.uint8(nan_mask), 1, cv2.INPAINT_NS
        )

        img_msg = self.cvbridge.cv2_to_imgmsg(interpolated_image, encoding="mono8")
        img_msg.header = depth_msg.header
        self.depth_publisher.publish(img_msg)
        self.process_odom(odom_msg)

    def process_odom(self, odom_msg: Odometry):
        new_odom = Odometry()
        new_odom.header = odom_msg.header
        new_odom.pose = odom_msg.pose
        new_odom.twist = odom_msg.twist

        if self.img_type == "d435i":
            new_odom.header.frame_id = "world_ros"
            new_odom.pose.pose.position.x = 0
            new_odom.pose.pose.position.y = 0
            new_odom.pose.pose.position.z = 0

            t, q = self.mat_to_pose(self.body_T_cam0)
            extrinsic_odom = Odometry()
            extrinsic_odom.header.frame_id = "world_ros"
            extrinsic_odom.child_frame_id = ""
            extrinsic_odom.header.stamp = rospy.Time.now()
            extrinsic_odom.pose.pose.position.x = float(t[0])
            extrinsic_odom.pose.pose.position.y = float(t[1])
            extrinsic_odom.pose.pose.position.z = float(t[2])
            extrinsic_odom.pose.pose.orientation.x = float(q[0])
            extrinsic_odom.pose.pose.orientation.y = float(q[1])
            extrinsic_odom.pose.pose.orientation.z = float(q[2])
            extrinsic_odom.pose.pose.orientation.w = float(q[3])
            self.extrinsic_publisher.publish(extrinsic_odom)

        elif self.img_type == "airsim":
            pass

        self.odom_publisher.publish(new_odom)

    def read_extrinsic(self):
        with open(self.extrinsic_file, "r") as f:
            data = yaml.safe_load(f)
        self.body_T_cam0 = self.opencv_matrix_to_numpy(data["body_T_cam0"])
        self.body_T_cam1 = self.opencv_matrix_to_numpy(data["body_T_cam1"])

    def opencv_matrix_to_numpy(self, mat_dict):
        rows = mat_dict["rows"]
        cols = mat_dict["cols"]
        data = mat_dict["data"]
        return np.array(data, dtype=np.float64).reshape((rows, cols))

    def mat_to_pose(self, mat44):
        t = mat44[:3, 3]
        q = quaternion_from_matrix(mat44)
        return t, q


def main():
    rosbag = "/mnt/c/Users/HITSZ/Desktop/Airsim_Datasets/rosbag"
    extrinsic_file = "src/Policy/Aeroseek/config/extrinsic.yaml"
    rospy.init_node("depth_process_node", anonymous=False)

    img_type = "d435i"
    depth_topic = "/camera/depth/image_rect_raw"
    odom_topic = "/vins_fusion/imu_propagate"

    # img_type = "airsim"
    # depth_topic = "/airsim_node/drone_1/front_center/DepthPlanner"
    # odom_topic = "/airsim_node/drone_1/odom_local_ros"

    cb = callback(img_type, extrinsic_file)
    msg_filter_depth_sub = message_filters.Subscriber(depth_topic, Image)
    msg_filter_odom_sub = message_filters.Subscriber(odom_topic, Odometry)
    sync = message_filters.ApproximateTimeSynchronizer(
        [msg_filter_depth_sub, msg_filter_odom_sub], queue_size=100, slop=0.1
    )
    sync.registerCallback(cb.depth_odom_callback)
    rospy.spin()


if __name__ == "__main__":
    main()
