#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import numpy as np
import math
from quadrotor_msgs.msg import PositionCommand
from nav_msgs.msg import Odometry

odom_topic = "/airsim_node/drone_1/odom_local_ros"
cmd_topic = "/position_cmd"

# 航点列表 [x, y, z]
waypoints = [
    [0, 5, -1],
    [5, 5, -1],
    [5, 0, -1],
    [0, 0, -1],
    [0, 0, -3],
    [0, 0, 10],
]
flight_time = 15.0  # 缩短一点时间，方便测试
rate_hz = 20

current_pos = [0, 0, 0]
current_yaw = 0.0


def odom_callback(data):
    global current_pos, current_yaw
    current_pos = [
        data.pose.pose.position.x,
        data.pose.pose.position.y,
        data.pose.pose.position.z,
    ]
    q = data.pose.pose.orientation
    siny_cosp = 2 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1 - 2 * (q.y * q.y + q.z * q.z)
    current_yaw = math.atan2(siny_cosp, cosy_cosp)


class Poly5Traj:
    def __init__(self, p0, p1, T):
        self.p0 = np.array(p0)
        self.p1 = np.array(p1)
        self.T = T

    def get_position(self, t):
        tau = min(t / self.T, 1.0)
        return self.p0 + (self.p1 - self.p0) * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)

    def get_velocity(self, t):
        tau = min(t / self.T, 1.0)
        # 五次多项式导数：(30t^2 - 60t^3 + 30t^4)
        return (self.p1 - self.p0) * (30 * tau**2 - 60 * tau**3 + 30 * tau**4) / self.T

    def get_acceleration(self, t):
        tau = min(t / self.T, 1.0)
        return (
            (self.p1 - self.p0) * (60 * tau - 180 * tau**2 + 120 * tau**3) / (self.T**2)
        )


if __name__ == "__main__":
    rospy.init_node("waypoint_flight_node")
    cmd_pub = rospy.Publisher(cmd_topic, PositionCommand, queue_size=10)
    odom_sub = rospy.Subscriber(odom_topic, Odometry, odom_callback)

    rospy.sleep(1.0)
    rate = rospy.Rate(rate_hz)

    # ================= 阶段 1: 转向初始航向 =================
    # 在起飞前，先转到指向第一个目标点的方向
    rospy.loginfo("阶段 1: 正在调整初始航向...")

    first_target = np.array(waypoints[0])
    # 计算从当前位置到第一个航点的角度
    diff = first_target - np.array(current_pos)
    init_target_yaw = math.atan2(diff[1], diff[0])

    while not rospy.is_shutdown():
        yaw_err = init_target_yaw - current_yaw
        yaw_err = (yaw_err + math.pi) % (2 * math.pi) - math.pi

        if abs(yaw_err) < 0.05:
            rospy.loginfo("航向对齐，开始飞行")
            break

        cmd = PositionCommand()
        cmd.header.stamp = rospy.Time.now()
        cmd.position.x, cmd.position.y, cmd.position.z = current_pos
        # 这里的指令 yaw 缓慢向目标靠近
        cmd.yaw = current_yaw + np.sign(yaw_err) * 0.05
        cmd_pub.publish(cmd)
        rate.sleep()

    # ================= 阶段 2: 航点飞行 + 航向随动 =================
    idx = 1
    t_waypoint = 0.0
    last_yaw = init_target_yaw  # 用于速度极小时保持航向

    while not rospy.is_shutdown():
        t_waypoint += 1.0 / rate_hz

        prev_pt = waypoints[(idx - 1) % len(waypoints)]
        curr_pt = waypoints[idx % len(waypoints)]
        traj = Poly5Traj(prev_pt, curr_pt, flight_time)

        pos = traj.get_position(t_waypoint)
        vel = traj.get_velocity(t_waypoint)
        acc = traj.get_acceleration(t_waypoint)

        # --- 核心修改：根据速度计算 Yaw ---
        # 如果速度向量足够大，则更新目标 Yaw
        if np.linalg.norm(vel[:2]) > 0.01:
            target_yaw = math.atan2(vel[1], vel[0])
            last_yaw = target_yaw
        else:
            target_yaw = last_yaw

        cmd = PositionCommand()
        cmd.header.stamp = rospy.Time.now()
        cmd.position.x, cmd.position.y, cmd.position.z = pos
        cmd.velocity.x, cmd.velocity.y, cmd.velocity.z = vel
        cmd.acceleration.x, cmd.acceleration.y, cmd.acceleration.z = acc
        cmd.yaw = target_yaw  # 使机头指向速度方向

        cmd_pub.publish(cmd)

        if t_waypoint >= flight_time:
            t_waypoint = 0
            idx = (idx + 1) % len(waypoints)
            rospy.loginfo(f"到达航点，转向下一个...")

        rate.sleep()
