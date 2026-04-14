import cv2
import time
import torch
import argparse
import numpy as np
import open3d as o3d
import torch.nn as nn
from threading import Lock
from ruamel.yaml import YAML
from cv_bridge import CvBridge
from scipy.spatial.transform import Rotation as R

import rospy
import tf2_ros
import message_filters
from nav_msgs.msg import Path
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32
from geometry_msgs.msg import Point
from std_msgs.msg import Header, Bool
from geometry_msgs.msg import PoseStamped
from quadrotor_msgs.msg import PositionCommand
from geometry_msgs.msg import TransformStamped
from visualization_msgs.msg import Marker, MarkerArray
from sensor_msgs.msg import PointCloud2, PointField, Image

from Aeroseek.model.nw_resnet_model import Aeroseek, load_model

# from Aeroseek.model.resnet_model import load_model, Aeroseek
import Aeroseek.model.utils.nw_utils as utils


class AeroseekNet:
    def __init__(self, config, model: Aeroseek, device: str):
        # init ros
        rospy.init_node("aeroseek_net", anonymous=False)
        # init params
        self.config = config
        self.arrived = False

        self.lock = Lock()
        self.cvbridge = CvBridge()

        self.Rotation_wc = None  # camera to world frame
        self.Rotation_cw = None  # world to camera frame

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
        # self.warm_up()
        # init sub and pub
        cmd_topic = self.config.cmd_topic
        odom_topic = self.config.odom_topic
        traj_topic = self.config.traj_topic
        depth_topic = self.config.depth_topic
        arrived_topic = self.config.arrived_topic
        time_distribution = self.config.time_distribution
        depth_traj_topic = self.config.depth_traj_topic

        self.last_depth_time = rospy.Time.now()
        self.depth_desired_rate = self.uav_param.depth_desired_rate

        self.now_pos = None
        self.now_vel = None
        self.odom = Odometry()
        self.odom_init = False
        self.goal_threshold = self.uav_param.goal_threshold
        self.goal_w = np.array([0, 0, self.uav_param.goal_height])

        self.depth_traj_pub = rospy.Publisher(depth_traj_topic, Image, queue_size=1)
        self.time_dist_pub_ = rospy.Publisher(time_distribution, Float32, queue_size=1)
        self.traj_pub = rospy.Publisher(traj_topic, MarkerArray, queue_size=1)
        self.arrived_pub = rospy.Publisher(arrived_topic, Bool, queue_size=1)
        self.cmd_pub = rospy.Publisher(cmd_topic, PositionCommand, queue_size=1)
        self.odom_sub = rospy.Subscriber(
            odom_topic, Odometry, self.callback_odometry, queue_size=1
        )
        self.goal_sub = rospy.Subscriber(
            "/move_base_simple/goal", PoseStamped, self.callback_set_goal, queue_size=1
        )
        msg_filter_depth_sub = message_filters.Subscriber(depth_topic, Image)
        msg_filter_odom_sub = message_filters.Subscriber(odom_topic, Odometry)
        sync = message_filters.ApproximateTimeSynchronizer(
            [msg_filter_depth_sub, msg_filter_odom_sub], queue_size=100, slop=0.1
        )
        sync.registerCallback(self.depth_odom_callback)
        self.tf_buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf_buffer)
        # ros timer
        rospy.sleep(1.0)  # wait connection...
        self.ctrl_time = None
        self.timer_ctrl = rospy.Timer(rospy.Duration(self.ctrl_dt), self.control_pub)
        print("Aeroseek Net Ready!")
        rospy.spin()

    def callback_set_goal(self, data: PoseStamped):
        self.goal_w = np.asarray(
            [data.pose.position.x, data.pose.position.y, self.uav_param.goal_height]
        )
        self.arrived = False
        arrived = Bool(False)
        self.arrived_pub.publish(arrived)
        print(
            f"New Goal: ({data.pose.position.x:.1f}, {data.pose.position.y:.1f}, {self.uav_param.goal_height:.1f})"
        )

    def callback_odometry(self, data: Odometry):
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

        self.now_pos = np.array(
            (
                self.odom.pose.pose.position.x,
                self.odom.pose.pose.position.y,
                self.odom.pose.pose.position.z,
            )
        )
        self.now_vel = np.array(
            (
                self.odom.twist.twist.linear.x,
                self.odom.twist.twist.linear.y,
                self.odom.twist.twist.linear.z,
            )
        )
        if (
            np.linalg.norm(self.now_pos - self.goal_w) < self.goal_threshold
            and not self.arrived
        ):
            print("Arrive!")
            self.arrived = True
            arrived = Bool(True)
            self.arrived_pub.publish(arrived)
        self.odom_init = True

    def prepare_model_input(self, odom_msg: Odometry):
        R_BC, T_BC, R_T_BC = self.uav_param.get_r_t_bc()
        Rotation_wb = (
            R.from_quat(
                [
                    odom_msg.pose.pose.orientation.x,
                    odom_msg.pose.pose.orientation.y,
                    odom_msg.pose.pose.orientation.z,
                    odom_msg.pose.pose.orientation.w,
                ]
            )
            .as_matrix()
            .astype(np.float32)
        )
        self.Rotation_wc = Rotation_wb @ R_BC
        self.Rotation_cw = self.Rotation_wc.T

        pos_w = np.array(
            [
                odom_msg.pose.pose.position.x,
                odom_msg.pose.pose.position.y,
                odom_msg.pose.pose.position.z,
            ]
        ).astype(np.float32)
        vel_w = np.array(
            [
                odom_msg.twist.twist.linear.x,
                odom_msg.twist.twist.linear.y,
                odom_msg.twist.twist.linear.z,
            ]
        ).astype(np.float32)
        acc_w = self.desire_acc
        vel_c = self.Rotation_cw @ vel_w
        acc_c = self.Rotation_cw @ acc_w
        rel_w = (self.goal_w - pos_w).astype(np.float32)
        goal_c = (
            self.Rotation_cw @ rel_w
        )  # same as (self.goal_w + T_BC) - (self.now_pos + T_BC)
        goal_c_dir = goal_c / np.linalg.norm(goal_c)

        x, y, z, w = R.from_matrix(self.Rotation_wc).as_quat()
        quat_wc = np.array([w, x, y, z], dtype=np.float32)

        return (
            pos_w,
            vel_w,
            acc_w,
            self.goal_w,
            vel_c,
            acc_c,
            goal_c,
            goal_c_dir,
            quat_wc,
            R_T_BC,
        )

    def get_tf_transform(self, ori_frame_id, dst_frame_id="world_ros"):
        try:
            tf_to_world: TransformStamped = self.tf_buffer.lookup_transform(
                dst_frame_id, ori_frame_id, rospy.Time(0), rospy.Duration(0.1)
            )
        except (
            tf2_ros.LookupException,
            tf2_ros.ConnectivityException,
            tf2_ros.ExtrapolationException,
        ) as ex:
            rospy.logwarn("Transform error: %s", str(ex))
            return None
        t = tf_to_world.transform.translation
        trans = np.array([t.x, t.y, t.z])
        q = tf_to_world.transform.rotation
        rotation = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        T = np.eye(4)
        T[:3, :3] = rotation
        T[:3, 3] = trans
        return T

    def depth_odom_callback(self, depth_msg: Image, odom_msg: Odometry):
        if not self.odom_init:
            return
        now = rospy.Time.now()
        if (now - self.last_depth_time).to_sec() < 1.0 / self.depth_desired_rate:
            return
        self.last_depth_time = now
        # 1. depth image process
        time0 = time.time()
        T_WC = self.get_tf_transform(depth_msg.header.frame_id)  # ned to ros
        cam_pos = T_WC[:3, 3]
        uav_pos = T_WC @ np.array(
            [
                -np.cos(np.deg2rad(self.uav_param.camera_pitch))
                * self.uav_param.camera_x_offset,
                0,
                -np.sin(np.deg2rad(self.uav_param.camera_pitch))
                * self.uav_param.camera_x_offset,
                1,
            ]
        ).reshape(-1, 1)
        uav_pos = uav_pos.reshape(-1)[:3]
        min_dis, max_dis = 0.03, 20.0
        scale = 1  # scale the m to m
        depth = self.cvbridge.imgmsg_to_cv2(depth_msg, "32FC1")
        origin_depth = depth.copy()
        print(depth.shape)
        if depth.shape[0] != self.height or depth.shape[1] != self.width:
            print("resize the depth img.")
            depth = cv2.resize(
                depth, (self.width, self.height), interpolation=cv2.INTER_NEAREST
            )
        depth = np.minimum(depth * scale, max_dis) / max_dis
        origin_depth = np.minimum(origin_depth * scale, max_dis) / max_dis
        nan_mask = np.isnan(depth) | (depth < min_dis)
        interpolated_image = cv2.inpaint(
            np.uint8(depth * 255), np.uint8(nan_mask), 1, cv2.INPAINT_NS
        )
        interpolated_image = interpolated_image.astype(np.float32) / 255.0
        depth = interpolated_image.reshape([1, self.height, self.width])
        print(depth.shape)
        # 2. prepare the network input
        (
            pos_w,
            vel_w,
            acc_w,
            goal_w,
            vel_c,
            acc_c,
            goal_c,
            goal_c_dir,
            quat_wc,
            R_T_BC,
        ) = self.prepare_model_input(
            odom_msg
        )  # quat_wc [wxyz]
        print(pos_w, uav_pos)
        pos_w = uav_pos
        cur_state_b = np.concatenate((np.zeros(3), vel_c, acc_c), axis=0).reshape(3, 3)
        # 3. network inference
        time1 = time.time()
        with torch.inference_mode():
            endstate_p, endstate_v, endstate_a, time_segment, best_traj_id = (
                self.model.test_policy(
                    depth=depth,
                    vel_c=vel_c,
                    acc_c=acc_c,
                    goal_c_dir=goal_c_dir,
                    uav_param=self.uav_param,
                )
            )
        print(endstate_p.shape, endstate_v.shape, endstate_a.shape, time_segment)
        print(self.now_pos, goal_w, goal_c_dir)
        # transform the end_state to world frame
        quat_wc = np.array([quat_wc]).repeat(5, axis=0)  # [5, 4]
        target_state = np.concatenate(
            (
                endstate_p[best_traj_id][0:1, :],
                endstate_v[best_traj_id][0:1, :],
                endstate_p[best_traj_id][1:2, :],
                endstate_v[best_traj_id][1:2, :],
                endstate_a[best_traj_id],
            ),
            axis=0,
        )
        target_state = utils.rotate(quat_wc, target_state)  # [2, 3]
        target_state[[0, 2], :] = target_state[[0, 2], :] + pos_w[None, :]
        cur_state = np.concatenate((pos_w, vel_w, acc_w), axis=0).reshape(3, 3)
        target_time_segment = time_segment[best_traj_id]
        self.time_dist_pub_.publish(Float32((target_time_segment[0])))
        print(cur_state.shape, target_state.shape)
        target_state = np.concatenate((cur_state, target_state), axis=0)  # [8, 3]

        with self.lock:
            self.optimal_poly_x = utils.Poly7Solver(
                target_state[0, 0],
                target_state[1, 0],
                target_state[2, 0],
                target_state[3, 0],
                target_state[4, 0],
                target_state[5, 0],
                target_state[6, 0],
                target_state[7, 0],
                target_time_segment[0],
                target_time_segment[1],
            )
            self.optimal_poly_y = utils.Poly7Solver(
                target_state[0, 1],
                target_state[1, 1],
                target_state[2, 1],
                target_state[3, 1],
                target_state[4, 1],
                target_state[5, 1],
                target_state[6, 1],
                target_state[7, 1],
                target_time_segment[0],
                target_time_segment[1],
            )
            self.optimal_poly_z = utils.Poly7Solver(
                target_state[0, 2],
                target_state[1, 2],
                target_state[2, 2],
                target_state[3, 2],
                target_state[4, 2],
                target_state[5, 2],
                target_state[6, 2],
                target_state[7, 2],
                target_time_segment[0],
                target_time_segment[1],
            )
            self.ctrl_time = 0.0
        time2 = time.time()
        print(
            f"Process Depth: {(time1-time0)*1000} ms, Model inference: {(time2-time1)*1000} ms"
        )
        self.visual_traj_data(
            cur_state,
            quat_wc,
            endstate_p,
            endstate_v,
            endstate_a,
            time_segment,
            best_traj_id,
            depth_img=origin_depth,
            cur_state_b=cur_state_b,
        )

    def control_pub(self, _timer):
        if self.ctrl_time is None:
            return
        if self.arrived:
            self.desire_init = False  # ready for next rollout
            return
        with self.lock:  # Python3.8: threads are scheduled using time slices, add the lock to ensure safety and publish frequency
            if self.ctrl_time > self.uav_param.segment_time:
                return
            self.ctrl_time += self.ctrl_dt * self.uav_param.vel_scale
            control_msg = PositionCommand()
            control_msg.header.stamp = rospy.Time.now()
            control_msg.trajectory_flag = control_msg.TRAJECTORY_STATUS_READY
            # get position x/y/z
            control_msg.position.x = self.optimal_poly_x.get_position(self.ctrl_time)
            control_msg.position.y = self.optimal_poly_y.get_position(self.ctrl_time)
            control_msg.position.z = self.optimal_poly_z.get_position(self.ctrl_time)
            # get velocity x/y/z
            control_msg.velocity.x = (
                self.optimal_poly_x.get_velocity(self.ctrl_time)
                * self.uav_param.vel_scale
            )
            control_msg.velocity.y = (
                self.optimal_poly_y.get_velocity(self.ctrl_time)
                * self.uav_param.vel_scale
            )
            control_msg.velocity.z = (
                self.optimal_poly_z.get_velocity(self.ctrl_time)
                * self.uav_param.vel_scale
            )
            # get acceleration x/y/z
            control_msg.acceleration.x = (
                self.optimal_poly_x.get_acceleration(self.ctrl_time)
                * self.uav_param.vel_scale
                * self.uav_param.vel_scale
            )
            control_msg.acceleration.y = (
                self.optimal_poly_y.get_acceleration(self.ctrl_time)
                * self.uav_param.vel_scale
                * self.uav_param.vel_scale
            )
            control_msg.acceleration.z = (
                self.optimal_poly_z.get_acceleration(self.ctrl_time)
                * self.uav_param.vel_scale
                * self.uav_param.vel_scale
            )
            # get desired state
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
            goal_dir = self.goal_w - self.desire_pos
            # print(self.desire_pos, self.desire_vel, self.desire_acc)
            yaw, yaw_dot = utils.calculate_yaw(
                self.desire_vel, goal_dir, self.last_yaw, self.ctrl_dt
            )
            self.last_yaw = yaw
            control_msg.yaw = yaw
            control_msg.yaw_dot = yaw_dot
            self.cmd_pub.publish(control_msg)
            self.desire_init = True

    def visual_traj_data(
        self,
        cur_state,
        quat_wc,
        endstate_p,
        endstate_v,
        endstate_a,
        time_segment,
        best_traj_id,
        depth_img=None,
        cur_state_b=None,
    ):
        traj_points = np.empty((0, 3), dtype=np.float32)
        marker_array = MarkerArray()
        pos_w = cur_state[0, :]
        traj_num = endstate_p.shape[0]

        header = rospy.Header(stamp=rospy.Time.now(), frame_id="world_ros")
        mid_points_marker = Marker()
        mid_points_marker.header = header
        mid_points_marker.ns = "mid_points"
        mid_points_marker.id = 1000
        mid_points_marker.type = Marker.SPHERE_LIST
        mid_points_marker.action = Marker.ADD
        mid_points_marker.scale.x = 0.2
        mid_points_marker.scale.y = 0.2
        mid_points_marker.scale.z = 0.2
        mid_points_marker.color.r = 1.0
        mid_points_marker.color.g = 1.0
        mid_points_marker.color.a = 1.0
        mid_points_marker.pose.orientation.w = 1.0

        end_points_marker = Marker()
        end_points_marker.header = header
        end_points_marker.ns = "end_points"
        end_points_marker.id = 1001
        end_points_marker.type = Marker.SPHERE_LIST
        end_points_marker.action = Marker.ADD
        end_points_marker.scale.x = 0.2
        end_points_marker.scale.y = 0.2
        end_points_marker.scale.z = 0.2
        end_points_marker.color.g = 1.0
        end_points_marker.color.b = 1.0
        end_points_marker.color.a = 1.0
        end_points_marker.pose.orientation.w = 1.0

        for traj_id in range(traj_num):
            target_state = np.concatenate(
                (
                    endstate_p[traj_id][0:1, :],  # Row 0: p_mid
                    endstate_v[traj_id][0:1, :],  # Row 1: v_mid
                    endstate_p[traj_id][1:2, :],  # Row 2: p_end
                    endstate_v[traj_id][1:2, :],  # Row 3: v_end
                    endstate_a[traj_id],
                ),
                axis=0,
            )
            target_time_segment = time_segment[traj_id]

            # target_state_b = target_state.copy()
            # target_state_b = np.concatenate((cur_state_b, target_state_b), axis=0)
            # poly_x_b = utils.Poly7Solver(
            #     *target_state_b[:, 0], target_time_segment[0], target_time_segment[1]
            # )
            # poly_y_b = utils.Poly7Solver(
            #     *target_state_b[:, 1], target_time_segment[0], target_time_segment[1]
            # )
            # poly_z_b = utils.Poly7Solver(
            #     *target_state_b[:, 2], target_time_segment[0], target_time_segment[1]
            # )

            target_state = utils.rotate(quat_wc, target_state)
            target_state[[0, 2], :] = target_state[[0, 2], :] + pos_w[None, :]
            target_state = np.concatenate((cur_state, target_state), axis=0)

            mid_points_marker.points.append(Point(*target_state[3, :]))
            end_points_marker.points.append(Point(*target_state[5, :]))

            poly_x = utils.Poly7Solver(
                *target_state[:, 0], target_time_segment[0], target_time_segment[1]
            )
            poly_y = utils.Poly7Solver(
                *target_state[:, 1], target_time_segment[0], target_time_segment[1]
            )
            poly_z = utils.Poly7Solver(
                *target_state[:, 2], target_time_segment[0], target_time_segment[1]
            )

            marker = Marker()
            marker.header.stamp = rospy.Time.now()
            marker.header.frame_id = "world_ros"
            marker.ns = "predicted_trajs"
            marker.id = traj_id
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.scale.x = 0.03
            marker.pose.orientation.w = 1.0

            if traj_id == best_traj_id:
                marker.color.g = 1.0
                marker.color.a = 1.0
                marker.scale.x = 0.05
            else:
                marker.color.r = 1.0
                marker.color.a = 0.4

            total_time = target_time_segment[1]
            if total_time > 0:
                for dt in np.linspace(0, total_time, 150):
                    point = Point()
                    point.x = poly_x.get_position(dt)
                    point.y = poly_y.get_position(dt)
                    point.z = poly_z.get_position(dt)
                    # if traj_id == best_traj_id:
                    #     traj_points = np.vstack(
                    #         (
                    #             traj_points,
                    #             np.array(
                    #                 [
                    #                     [
                    #                         poly_x_b.get_position(dt),
                    #                         poly_y_b.get_position(dt),
                    #                         poly_z_b.get_position(dt),
                    #                     ]
                    #                 ]
                    #             ),
                    #         )
                    #     )
                    marker.points.append(point)
            marker_array.markers.append(marker)

        marker_array.markers.append(mid_points_marker)
        marker_array.markers.append(end_points_marker)
        if marker_array.markers:
            self.traj_pub.publish(marker_array)
        # if depth_img is not None:
        #     self.publish_depth_with_traj(depth_img, traj_points)

    def publish_depth_with_traj(self, depth_img, trajectory_points):
        height = depth_img.shape[0]
        width = depth_img.shape[1]
        fov_deg = 90
        hfov = np.deg2rad(fov_deg)
        fx = (width * 0.5) / np.tan(hfov * 0.5)
        fy = fx  # 假设方形像素
        cx, cy = width / 2, height / 2
        traj_cam = trajectory_points

        # 投影
        u = (-fx * traj_cam[:, 1] / traj_cam[:, 0] + cx).astype(int)
        v = (-fy * traj_cam[:, 2] / traj_cam[:, 0] + cy).astype(int)

        # 可视化
        depth_img_ = 20 * depth_img
        img_vis = cv2.cvtColor((depth_img * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for ui, vi in zip(u, v):
            if 0 <= ui < width and 0 <= vi < height:
                cv2.circle(img_vis, (ui, vi), 3, (0, 0, 255), -1)

        # 转 ROS Image 发布
        ros_img = self.cvbridge.cv2_to_imgmsg(img_vis, encoding="bgr8")
        ros_img.header.stamp = rospy.Time.now()
        ros_img.header.frame_id = "camera_ros"
        self.depth_traj_pub.publish(ros_img)

    def warm_up(self):
        depth = np.zeros(shape=[1, 1, self.height, self.width], dtype=np.float32)
        obs = np.zeros(shape=[1, 9], dtype=np.float32)
        # obs_input = self.prepare_input_observation(obs)
        # network_output = self.policy(torch.from_numpy(depth).to(self.device), obs_input.to(self.device))
        # self.process_output(network_output.cpu().numpy(), return_all_preds=True)


# 39582.0 37038.0 974.0
def main():
    # Initialize model optimizer param
    all_args = utils.load_config("results/20250910_111256/all_args.json")
    all_args.vel_max = 5
    # all_args.ckpt_path = "results/20250913_203857/checkpoint-60420/model.safetensors"
    all_args.ckpt_path = "results/20250910_111256/checkpoint-56780/model.safetensors"
    # all_args.ckpt_path = "results/20250914_123639/checkpoint-300000/model.safetensors"
    # all_args.ckpt_path = "results/20250913_203857/checkpoint-60420/model.safetensors"
    # all_args.ckpt_path = "results/20250912_235412/checkpoint-117780/model.safetensors"
    all_args.ctrl_dt = 0.02
    all_args.traj_topic = "/traj_data"
    all_args.cmd_topic = "/position_cmd"
    all_args.depth_traj_topic = "/depth_with_traj"
    all_args.time_distribution = "/time_distribution"
    all_args.arrived_topic = "/airsim_node/drone_1/arrived"
    all_args.odom_topic = "/airsim_node/drone_1/odom_local_ros"
    all_args.depth_topic = "/airsim_node/drone_1/front_center/DepthPlanner"
    # Load model
    model = load_model(all_args)
    model.eval()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    # Initialize Net
    aeroseek = AeroseekNet(config=all_args, model=model, device=all_args.device)


if __name__ == "__main__":
    main()
