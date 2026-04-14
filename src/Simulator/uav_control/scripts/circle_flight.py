#!/usr/bin/env python3
import rospy
import numpy as np
from quadrotor_msgs.msg import PositionCommand
from nav_msgs.msg import Odometry

odom_topic = "/airsim_node/drone_1/odom_local_ros"
cmd_topic = "/position_cmd"

# 圆形飞行参数
center_x = 0  # 圆心X
center_y = 0  # 圆心Y
radius = 20  # 半径
height = 10  # 高度
angular_speed = 0.03  # 角速度 (rad/s)
yaw = 0

current_pos = [0, 0, 0]


def odom_callback(data):
    global current_pos
    current_pos = [
        data.pose.pose.position.x,
        data.pose.pose.position.y,
        data.pose.pose.position.z,
    ]


if __name__ == "__main__":
    rospy.init_node("circle_flight_node", anonymous=False)
    cmd_pub = rospy.Publisher(cmd_topic, PositionCommand, queue_size=10)
    odom_sub = rospy.Subscriber(odom_topic, Odometry, odom_callback, queue_size=10)

    rospy.sleep(1.0)
    print(f"Starting circle flight: radius={radius}, height={height}")

    rate = rospy.Rate(20)
    time_start = rospy.Time.now().to_sec()

    while not rospy.is_shutdown():
        t = rospy.Time.now().to_sec() - time_start

        # 计算圆形轨迹位置
        angle = angular_speed * t
        target_x = center_x + radius * np.cos(angle)
        target_y = center_y + radius * np.sin(angle)
        target_z = height

        # 计算速度 (导数)
        vel_x = -radius * angular_speed * np.sin(angle)
        vel_y = radius * angular_speed * np.cos(angle)
        vel_z = 0

        # 计算加速度 (二阶导数)
        acc_x = -radius * angular_speed**2 * np.cos(angle)
        acc_y = -radius * angular_speed**2 * np.sin(angle)
        acc_z = 0

        cmd = PositionCommand()
        cmd.position.x = target_x
        cmd.position.y = target_y
        cmd.position.z = target_z
        cmd.velocity.x = vel_x
        cmd.velocity.y = vel_y
        cmd.velocity.z = vel_z
        cmd.acceleration.x = acc_x
        cmd.acceleration.y = acc_y
        cmd.acceleration.z = acc_z
        cmd.yaw = angle  # 偏航角跟随飞行方向

        cmd_pub.publish(cmd)
        rate.sleep()
