import os
import cv2
import json
import glob
import math
import time
import numpy as np
import open3d as o3d
from tqdm import tqdm
import joblib as joblib
from pathlib import Path
from scipy.spatial import cKDTree
from typing import List, Tuple, Optional
from scipy.spatial.transform import Rotation as R

import rospy
from nav_msgs.msg import Odometry

# 39582, 37038.5, 974 airsim origin
# 52082, 37038.5, 1114 airsim pcd


class PointCloud_KDtree:
    def __init__(
        self,
        odom_topic=None,
        kdtree_file_path=None,
    ):
        rospy.init_node("safe_metric_node", anonymous=False)
        self.min_safe_distance = 99999
        self.max_safe_distance = -1
        self.odom_topic = odom_topic
        self.kdtree_file_path = kdtree_file_path
        self.point_offset = np.array([-125, 0, -1.4])

        self.load_file()
        self.odom_sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_cb, queue_size=1)
        rospy.spin()

    def load_file(self):
        print("It takes time.")
        self.kdtree = joblib.load(self.kdtree_file_path)
        print("Load success.")

    def check_distance(self, query_points, radius=1.5, frame_id="ros"):
        if frame_id == "ros":
            distances, _ = self.kdtree.query(
                query_points, k=1
            )
            return distances
        elif frame_id == "airsim":
            query_points = query_points.copy()
            query_points[1] *= -1
            query_points[2] *= -1
            distances, _ = self.kdtree.query(
                query_points, k=1
            )
            return distances
        
    def odom_cb(self, odom_msg: Odometry):
        point = np.array([odom_msg.pose.pose.position.x,odom_msg.pose.pose.position.y,odom_msg.pose.pose.position.z])
        point = point + self.point_offset
        distance = self.check_distance(point)
        print(distance)
        if distance > self.max_safe_distance:
            self.max_safe_distance = distance
        if distance < self.min_safe_distance:
            self.min_safe_distance = distance
        print(f"Max distance: {self.max_safe_distance:2f}, Min distance: {self.min_safe_distance:2f}")
    

def main():
    odom_topic = "/airsim_node/drone_1/odom_local_ros"
    kd_tree_file = "/mnt/c/Users/HITSZ/Desktop/Airsim_Datasets/demo1_0.2.pkl"
    kd_tree = PointCloud_KDtree(odom_topic=odom_topic, kdtree_file_path=kd_tree_file)

if __name__ == "__main__":
    main()