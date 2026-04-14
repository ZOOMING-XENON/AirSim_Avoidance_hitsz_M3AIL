#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
import numpy as np
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped

class TrajectoryPublisher:
    def __init__(self):
        rospy.init_node("trajectory_publisher", anonymous=True)

        # 参数
        self.odom_topic = rospy.get_param("~odom_topic", "/vins_fusion/imu_propagate")
        self.frame_id = rospy.get_param("~frame_id", "world_ros")
        self.save_distance = rospy.get_param("~save_distance", 0.5)  # m

        # Publisher
        self.path_pub = rospy.Publisher("trajectory", Path, queue_size=1)

        # Path 初始化
        self.path = Path()
        self.path.header.frame_id = self.frame_id
        self.last_pos = None

        self.k = 0.0005
        self.b = 0
        self.t = 0

        # Subscriber
        rospy.Subscriber(self.odom_topic, Odometry, self.odom_callback)

    def odom_callback(self, msg):
        # 当前 UAV 位置
        self.t += 1
        
        z_offset = self.k * self.t + self.b
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        z = msg.pose.pose.position.z
        current_pos = np.array([x, y, z + z_offset])

        # 如果是第一个点，或者位移超过阈值
        if self.last_pos is None or np.linalg.norm(current_pos - self.last_pos) >= self.save_distance:
            pose = PoseStamped()
            pose.header = msg.header
            pose.header.frame_id = self.frame_id
            pose.pose = msg.pose.pose
            pose.pose.position.z = current_pos[-1]

            self.path.header.stamp = rospy.Time.now()
            self.path.poses.append(pose)
            self.path_pub.publish(self.path)

            self.last_pos = current_pos

    def run(self):
        rospy.spin()

if __name__ == "__main__":
    try:
        node = TrajectoryPublisher()
        node.run()
    except rospy.ROSInterruptException:
        pass
