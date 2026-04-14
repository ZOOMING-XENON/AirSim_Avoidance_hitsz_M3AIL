#!/usr/bin/env python3
import rospy
from quadrotor_msgs.msg import PositionCommand
from nav_msgs.msg import Odometry

odom_topic = "/airsim_node/drone_1/odom_local_ros"
cmd_topic = "/position_cmd"

current_pos = [0, 0, 1]
current_vel = [0, 0, 0]


def odom_callback(data):
    global current_pos, current_vel
    current_pos = [
        data.pose.pose.position.x,
        data.pose.pose.position.y,
        data.pose.pose.position.z,
    ]
    current_vel = [
        data.twist.twist.linear.x,
        data.twist.twist.linear.y,
        data.twist.twist.linear.z,
    ]


if __name__ == "__main__":
    rospy.init_node("hover_node", anonymous=False)
    cmd_pub = rospy.Publisher(cmd_topic, PositionCommand, queue_size=10)
    odom_sub = rospy.Subscriber(odom_topic, Odometry, odom_callback, queue_size=10)

    rospy.sleep(1.0)  # 等待odom数据

    print(f"Hovering at position: {current_pos}")

    rate = rospy.Rate(20)  # 20Hz
    while not rospy.is_shutdown():
        cmd = PositionCommand()
        cmd.position.x = current_pos[0]
        cmd.position.y = current_pos[1]
        cmd.position.z = current_pos[2]
        cmd.velocity.x = 0
        cmd.velocity.y = 0
        cmd.velocity.z = 0
        cmd.acceleration.x = 0
        cmd.acceleration.y = 0
        cmd.acceleration.z = 0
        cmd.yaw = 0
        cmd_pub.publish(cmd)
        rate.sleep()
