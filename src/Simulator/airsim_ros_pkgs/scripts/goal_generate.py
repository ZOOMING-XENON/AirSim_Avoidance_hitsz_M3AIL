#!/usr/bin/env python3
import rospy
import math
import tf
import time
import numpy as np
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped

class GoalPublisher:
    def __init__(self, height=3.0):
        self.height = height
        self.got_goal = False
        self.goal_pub = rospy.Publisher("/move_base_simple/goal", PoseStamped, queue_size=1)
        time.sleep(1)
        rospy.Subscriber("/airsim_node/drone_1/odom_local_ros", Odometry, self.odom_cb)
        time.sleep(1)

    def odom_cb(self, msg: Odometry):
        if self.got_goal:  # 只运行一次
            return
        # 当前位姿
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        # 提取 yaw
        q = msg.pose.pose.orientation
        _, _, yaw = tf.transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])

        # 前方 50 m
        yaw = np.random.uniform(-math.pi, math.pi)
        noise_x = np.random.uniform(-1.0, 1.0)
        noise_y = np.random.uniform(-1.0, 1.0)

        target_x = x + 50.0 * math.cos(yaw) + 4 + noise_x
        target_y = y + 50.0 * math.sin(yaw) + 4 + noise_y

        target_x = x + 50.0 * math.cos(yaw) + 4
        target_y = y + 50.0 * math.sin(yaw) + 4
        target_z = self.height

        # 构造目标消息
        goal = PoseStamped()
        goal.header.stamp = rospy.Time.now()
        goal.header.frame_id = "map"   # 根据需要改成 world/map/local_frame
        goal.pose.position.x = target_x
        goal.pose.position.y = target_y
        goal.pose.position.z = target_z
        goal.pose.orientation = msg.pose.pose.orientation  # 保持相同朝向

        rospy.loginfo("Publishing goal: (%.2f, %.2f, %.2f)" % (target_x, target_y, target_z))
        self.goal_pub.publish(goal)

        self.got_goal = True

if __name__ == "__main__":
    rospy.init_node("goal_publisher_node")
    height = rospy.get_param("~goal_height", 2.0)
    GoalPublisher(height)
    rospy.spin()
