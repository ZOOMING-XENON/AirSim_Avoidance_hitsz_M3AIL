import cv2
import time
import torch
import argparse
import numpy as np
import open3d as o3d
import torch.nn as nn
from threading import Lock
from ruamel.yaml import YAML
import cosysairsim as airsim
from cv_bridge import CvBridge
from scipy.spatial.transform import Rotation as R

import rospy
from nav_msgs.msg import Path
from std_msgs.msg import Header, Bool
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from quadrotor_msgs.msg import PositionCommand
from sensor_msgs.msg import PointCloud2, PointField, Image

from Aeroseek.model.vit_model import Aeroseek, load_model

# from Aeroseek.model.resnet_model import load_model, Aeroseek
import Aeroseek.model.utils.utils as utils


class AeroseekNet:
    def __init__(self, config, model: Aeroseek, device: str):
        # init ros
        rospy.init_node("aeroseek_net", anonymous=False)
        # init params
        self.takeoff = False
        self.config = config
        self.lock = Lock()
        self.cvbridge = CvBridge()
        self.Rotation_wb = None
        self.Rotation_bw = None
        self.arrived = False
        self.last_yaw = 0.0
        self.desire_init = False
        self.desire_pos = None
        self.desire_vel = None
        self.desire_acc = None
        self.optimal_poly_x = None
        self.optimal_poly_y = None
        self.optimal_poly_z = None
        self.ctrl_dt = self.config.ctrl_dt
        self.width = self.config.img_width
        self.height = self.config.img_height
        self.uav_param = utils.UAVParam(self.config)
        # init model
        self.model = model
        self.device = device
        torch.set_grad_enabled(False)
        self.warm_up()
        # init sub and pub
        cmd_topic = self.config.cmd_topic
        odom_topic = self.config.odom_topic
        traj_topic = self.config.traj_topic
        depth_topic = self.config.depth_topic
        arrived_topic = self.config.arrived_topic
        self.odom = Odometry()
        self.pos_now = None
        self.odom_init = False
        self.goal = np.array([0, 0, 2])
        self.traj_pub = rospy.Publisher(traj_topic, Path, queue_size=1)
        self.arrived_pub = rospy.Publisher(arrived_topic, Bool, queue_size=1)
        self.cmd_pub = rospy.Publisher(cmd_topic, PositionCommand, queue_size=1)
        self.depth_sub = rospy.Subscriber(
            depth_topic, Image, self.callback_depth, queue_size=1
        )
        self.odom_sub = rospy.Subscriber(
            odom_topic, Odometry, self.callback_odometry, queue_size=1
        )
        self.goal_sub = rospy.Subscriber(
            "/move_base_simple/goal", PoseStamped, self.callback_set_goal, queue_size=1
        )
        # ros timer
        rospy.sleep(1.0)  # wait connection...
        self.ctrl_time = None
        self.traj_id = 0
        self.timer_ctrl = rospy.Timer(rospy.Duration(self.ctrl_dt), self.control_pub)
        print("Aeroseek Net Ready!")
        rospy.spin()

    def callback_set_goal(self, data):
        self.goal = np.asarray([data.pose.position.x, data.pose.position.y, 2])
        self.arrived = False
        arrived = Bool(False)
        self.arrived_pub.publish(arrived)
        print(f"New Goal: ({data.pose.position.x:.1f}, {data.pose.position.y:.1f})")

    def callback_odometry(self, data):
        self.odom = data
        if not self.desire_init:
            self.desire_pos = np.array(
                (
                    self.odom.pose.pose.position.x,
                    self.odom.pose.pose.position.y,
                    self.odom.pose.pose.position.z,
                )
            )
            self.desire_vel = np.array(
                (
                    self.odom.twist.twist.linear.x,
                    self.odom.twist.twist.linear.y,
                    self.odom.twist.twist.linear.z,
                )
            )
            self.desire_acc = np.array((0.0, 0.0, 0.0))
            ypr = R.from_quat(
                [
                    self.odom.pose.pose.orientation.x,
                    self.odom.pose.pose.orientation.y,
                    self.odom.pose.pose.orientation.z,
                    self.odom.pose.pose.orientation.w,
                ]
            ).as_euler("ZYX", degrees=False)
            self.last_yaw = ypr[0]

        self.pos_now = np.array(
            (
                self.odom.pose.pose.position.x,
                self.odom.pose.pose.position.y,
                self.odom.pose.pose.position.z,
            )
        )
        if np.linalg.norm(self.pos_now - self.goal) < 4 and not self.arrived:
            print("Arrive!")
            self.arrived = True
            arrived = Bool(True)
            self.arrived_pub.publish(arrived)
        self.odom_init = True

    def callback_depth(self, data):
        if not self.odom_init:
            return
        # 1. Depth Image Process
        min_dis, max_dis = 0.03, 20.0
        scale = 1
        depth = self.cvbridge.imgmsg_to_cv2(data, "32FC1")
        time0 = time.time()
        if depth.shape[0] != self.height or depth.shape[1] != self.width:
            print("resize the depth img.")
            depth = cv2.resize(
                depth, (self.width, self.height), interpolation=cv2.INTER_NEAREST
            )
        depth = np.minimum(depth * scale, max_dis) / max_dis
        nan_mask = np.isnan(depth) | (depth < min_dis)
        interpolated_image = cv2.inpaint(
            np.uint8(depth * 255), np.uint8(nan_mask), 1, cv2.INPAINT_NS
        )
        interpolated_image = interpolated_image.astype(np.float32) / 255.0
        depth = interpolated_image.reshape([1, self.height, self.width])
        print(depth.shape)
        # 2. prepare the network input
        pos_w, vel_b, acc_b, quat_wb, goal_w, vel_w, acc_w = self.process_odom()  # quat_wb [wxyz]
        # 3. network inference
        time1 = time.time()
        with torch.inference_mode():
            end_state = self.model.test_policy(
                depth=depth,
                pos_w=pos_w,
                vel_b=vel_b,
                acc_b=acc_b,
                quat_wb=quat_wb,
                goal_w=goal_w,
                uav_param=self.uav_param,
            )
        end_state = end_state[0]  # [self.traj_num, 9]
        print(end_state.shape)
        target_state = end_state.reshape(-1, 3)
        quat_wb = np.array([quat_wb]).repeat(self.uav_param.traj_num * 3, axis=0)
        print(quat_wb.shape)
        target_state = utils.rotate(quat_wb, target_state).reshape(-1, 3, 3)
        target_state[:, 0, :] = target_state[:, 0, :] + pos_w  # [traj_num, 3, 3]
        print(target_state.shape)
        cur_state = np.concatenate(
            (pos_w, vel_w, acc_w), axis=0
        ).reshape(1, 3, 3)
        print(target_state.shape)
        target_state = np.concatenate((cur_state, target_state), axis=0)  # [4, 3, 3]
        print(target_state.shape)
        with self.lock:
            self.optimal_poly_x = []
            self.optimal_poly_y = []
            self.optimal_poly_z = []
            for traj_id in range(self.uav_param.traj_num):
                optimal_poly_x = utils.Poly5Solver(
                    target_state[traj_id, 0, 0],
                    target_state[traj_id, 1, 0],
                    target_state[traj_id, 2, 0],
                    target_state[traj_id + 1, 0, 0],
                    target_state[traj_id + 1, 1, 0],
                    target_state[traj_id + 1, 2, 0],
                    self.uav_param.segment_time,
                )
                optimal_poly_y = utils.Poly5Solver(
                    target_state[traj_id, 0, 1],
                    target_state[traj_id, 1, 1],
                    target_state[traj_id, 2, 1],
                    target_state[traj_id + 1, 0, 1],
                    target_state[traj_id + 1, 1, 1],
                    target_state[traj_id + 1, 2, 1],
                    self.uav_param.segment_time,
                )
                optimal_poly_z = utils.Poly5Solver(
                    target_state[traj_id, 0, 2],
                    target_state[traj_id, 1, 2],
                    target_state[traj_id, 2, 2],
                    target_state[traj_id + 1, 0, 2],
                    target_state[traj_id + 1, 1, 2],
                    target_state[traj_id + 1, 2, 2],
                    self.uav_param.segment_time,
                )
                self.optimal_poly_x.append(optimal_poly_x)
                self.optimal_poly_y.append(optimal_poly_y)
                self.optimal_poly_z.append(optimal_poly_z)
                self.ctrl_time = 0.0
                self.traj_id = 0
        time2 = time.time()
        print(
            f"Process Depth: {(time1-time0)*1000} ms, Model inference: {(time2-time1)*1000} ms"
        )
        self.visual_traj_data()

    def control_pub(self, _timer):
        if self.takeoff == False:
            control_msg = PositionCommand()
            control_msg.position.x = self.desire_pos[0]
            control_msg.position.y = self.desire_pos[1]
            control_msg.position.z = 2
            self.cmd_pub.publish(control_msg)
            self.takeoff = True
            return
        if self.ctrl_time is None or self.traj_id >= self.uav_param.traj_num:
            return
        if self.arrived:
            self.desire_init = False  # ready for next rollout
            return
        with self.lock:  # Python3.8: threads are scheduled using time slices, add the lock to ensure safety and publish frequency
            self.ctrl_time += self.ctrl_dt
            if self.ctrl_time > self.uav_param.segment_time:
                self.traj_id += 1
                self.ctrl_time = 0.0
                if self.traj_id >= self.uav_param.traj_num:
                    return 
            control_msg = PositionCommand()
            control_msg.header.stamp = rospy.Time.now()
            control_msg.trajectory_flag = control_msg.TRAJECTORY_STATUS_READY
            control_msg.position.x = self.optimal_poly_x[self.traj_id].get_position(
                self.ctrl_time
            )
            control_msg.position.y = self.optimal_poly_y[self.traj_id].get_position(
                self.ctrl_time
            )
            control_msg.position.z = self.optimal_poly_z[self.traj_id].get_position(
                self.ctrl_time
            )
            control_msg.velocity.x = self.optimal_poly_x[self.traj_id].get_velocity(
                self.ctrl_time
            )
            control_msg.velocity.y = self.optimal_poly_y[self.traj_id].get_velocity(
                self.ctrl_time
            )
            control_msg.velocity.z = self.optimal_poly_z[self.traj_id].get_velocity(
                self.ctrl_time
            )
            control_msg.acceleration.x = self.optimal_poly_x[
                self.traj_id
            ].get_acceleration(self.ctrl_time)
            control_msg.acceleration.y = self.optimal_poly_y[
                self.traj_id
            ].get_acceleration(self.ctrl_time)
            control_msg.acceleration.z = self.optimal_poly_z[
                self.traj_id
            ].get_acceleration(self.ctrl_time)
            self.desire_pos = np.array(
                [control_msg.position.x, control_msg.position.y, control_msg.position.z]
            )
            self.desire_vel = np.array(
                [control_msg.velocity.x, control_msg.velocity.y, control_msg.velocity.z]
            )
            self.desire_acc = np.array(
                [
                    control_msg.acceleration.x,
                    control_msg.acceleration.y,
                    control_msg.acceleration.z,
                ]
            )
            goal_dir = self.goal - self.desire_pos
            yaw, yaw_dot = utils.calculate_yaw(
                self.desire_vel, goal_dir, self.last_yaw, self.ctrl_dt
            )
            self.last_yaw = yaw
            control_msg.yaw = yaw
            control_msg.yaw_dot = yaw_dot
            self.desire_init = True
            self.cmd_pub.publish(control_msg)

    def process_odom(self):
        self.Rotation_wb = R.from_quat(
            [
                self.odom.pose.pose.orientation.x,
                self.odom.pose.pose.orientation.y,
                self.odom.pose.pose.orientation.z,
                self.odom.pose.pose.orientation.w,
            ]
        ).as_matrix()
        Rotation_bw = self.Rotation_wb.transpose()

        vel_w = self.desire_vel
        vel_b = np.dot(Rotation_bw, vel_w)
        acc_w = self.desire_acc
        acc_b = np.dot(Rotation_bw, acc_w)

        quat = [
            self.odom.pose.pose.orientation.w,
            self.odom.pose.pose.orientation.x,
            self.odom.pose.pose.orientation.y,
            self.odom.pose.pose.orientation.z,
        ]
        return self.pos_now, vel_b, acc_b, quat, self.goal, vel_w, acc_w

    def visual_traj_data(self):
        pred_traj = Path()
        pred_traj.header.stamp = rospy.Time.now()
        pred_traj.header.frame_id = "world_ros"
        with self.lock:
            for traj_id in range(self.uav_param.traj_num):
                for dt in np.linspace(0, self.uav_param.segment_time, 50):
                    pose = PoseStamped()
                    pose.header = pred_traj.header
                    pose.pose.position.x = self.optimal_poly_x[traj_id].get_position(dt)
                    pose.pose.position.y = self.optimal_poly_y[traj_id].get_position(dt)
                    pose.pose.position.z = self.optimal_poly_z[traj_id].get_position(dt)
                    pose.pose.orientation.w = 1
                    pred_traj.poses.append(pose)
        self.traj_pub.publish(pred_traj)

    def warm_up(self):
        depth = np.zeros(shape=[1, 1, self.height, self.width], dtype=np.float32)
        obs = np.zeros(shape=[1, 9], dtype=np.float32)
        # obs_input = self.prepare_input_observation(obs)
        # network_output = self.policy(torch.from_numpy(depth).to(self.device), obs_input.to(self.device))
        # self.process_output(network_output.cpu().numpy(), return_all_preds=True)


def main():
    # Initialize model optimizer param
    all_args = utils.load_config_with_ruamel("src/Policy/Aeroseek/config/config.yaml")
    all_args.ckpt_path = "results/20250813_052844/checkpoint-123340/model.safetensors"
    # Load model
    model = load_model(all_args)
    model.eval()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    # Initialize Net
    aeroseek = AeroseekNet(config=all_args, model=model, device=all_args.device)


if __name__ == "__main__":
    main()
