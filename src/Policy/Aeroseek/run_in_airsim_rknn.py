import cv2
import time
import numpy as np
from threading import Lock
from ruamel.yaml import YAML
from cv_bridge import CvBridge
from scipy.spatial.transform import Rotation as R

from rknn.api import RKNN

import rospy
import tf2_ros
import message_filters
from nav_msgs.msg import Path
from std_msgs.msg import Header, Bool
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
from quadrotor_msgs.msg import PositionCommand
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import PointCloud2, PointField, Image

from Aeroseek.model.resnet_model import Aeroseek, load_model

# from Aeroseek.model.resnet_model import load_model, Aeroseek
import Aeroseek.model.utils.utils as utils


class AeroseekNet:
    def __init__(self, config):
        # init ros
        rospy.init_node("aeroseek_net", anonymous=False)
        # init params
        self.config = config

        self.takeoff = False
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
        self.rknn = None
        self.init_model(self.config)
        # self.warm_up()
        # init sub and pub
        cmd_topic = self.config.cmd_topic
        odom_topic = self.config.odom_topic
        traj_topic = self.config.traj_topic
        depth_topic = self.config.depth_topic
        arrived_topic = self.config.arrived_topic

        self.depth_desired_rate = self.uav_param.depth_desired_rate
        self.last_depth_time = rospy.Time.now()

        self.now_pos = None
        self.now_vel = None
        self.odom = Odometry()
        self.odom_init = False
        self.goal_threshold = self.uav_param.goal_threshold
        self.goal_w = np.array([0, 0, self.uav_param.goal_height])

        self.traj_pub = rospy.Publisher(traj_topic, Path, queue_size=1)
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
            [msg_filter_depth_sub, msg_filter_odom_sub],
            queue_size=100,
            slop=0.1
        )
        sync.registerCallback(self.depth_odom_callback)
        self.tf_buffer = tf2_ros.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf_buffer)
        # ros timer
        rospy.sleep(1.0)  # wait connection...
        self.ctrl_time = None
        self.traj_id = 0
        self.timer_ctrl = rospy.Timer(rospy.Duration(self.ctrl_dt), self.control_pub)
        print("Aeroseek Net Ready!")
        rospy.spin()

    def init_model(self, config):
        QUANTIZE_ON = False
        DATASETS = None
        self.rknn = RKNN()
        host_name = config.device
        onnx_model = config.ckpt_path
        # pre-process config
        print('--> Config model')
        self.rknn.config(target_platform='rk3588')
        print('done')
        # Load ONNX model
        print('--> Loading model')
        ret = self.rknn.load_onnx(model=onnx_model, inputs=['depth', 'obs_s'], input_size_list=[[1, 1, 96, 128], [1, 9]],outputs=['output'])
        if ret != 0:
            print('Load model failed!')
            exit(ret)
        print('done')
        # Build model
        print('--> Building model')
        ret = self.rknn.build(do_quantization=QUANTIZE_ON, dataset=DATASETS)
        if ret != 0:
            print('Build model failed!')
            exit(ret)
        print('done')
        # Init runtime environment
        print('--> Init runtime environment')
        ret = self.rknn.init_runtime()
        # ret = self.rknn.init_runtime(target="rk3588", device_id="192.168.3.250:5555", core_mask=RKNN.NPU_CORE_ALL)
        if ret != 0:
            print('Init runtime environment failed')
            exit(ret)
        print('done')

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
            ),dtype=np.float32,
        )
        self.now_vel = np.array(
            [
                self.odom.twist.twist.linear.x,
                self.odom.twist.twist.linear.y,
                self.odom.twist.twist.linear.z,
            ],dtype=np.float32,
        )
        if np.linalg.norm(self.now_pos - self.goal_w) < self.goal_threshold and not self.arrived:
            print("Arrive!")
            self.arrived = True
            arrived = Bool(True)
            self.arrived_pub.publish(arrived)
        self.odom_init = True

    def prepare_model_input(self, odom_msg: Odometry):
        R_BC, T_BC, R_T_BC = self.uav_param.get_r_t_bc()
        Rotation_wb = R.from_quat(
            [
                odom_msg.pose.pose.orientation.x,
                odom_msg.pose.pose.orientation.y,
                odom_msg.pose.pose.orientation.z,
                odom_msg.pose.pose.orientation.w,
            ]
        ).as_matrix()
        self.Rotation_wc = np.matmul(Rotation_wb, R_BC)
        self.Rotation_cw = self.Rotation_wc.T

        pos_w = np.array(
            [
                odom_msg.pose.pose.position.x,
                odom_msg.pose.pose.position.y,
                odom_msg.pose.pose.position.z,
            ]
        )
        vel_w = np.array(
            [
                odom_msg.twist.twist.linear.x,
                odom_msg.twist.twist.linear.y,
                odom_msg.twist.twist.linear.z,
            ]
        )
        vel_c = np.dot(self.Rotation_cw, vel_w)
        acc_w = self.desire_acc
        acc_c = np.dot(self.Rotation_cw, acc_w)
        goal_c = np.dot(
            self.Rotation_cw, self.goal_w - pos_w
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

    def prepare_obs(self, pos_w, vel_w, acc_w, goal_w, vel_c, acc_c, goal_c, goal_c_dir, quat_wc):
        vel_c = np.expand_dims(vel_c, axis=0)
        acc_c = np.expand_dims(acc_c, axis=0)
        goal_c_dir = np.expand_dims(goal_c_dir, axis=0)
        vel_acc_norm_c = self.uav_param.normalize_obs(np.hstack((vel_c, acc_c)))
        obs_norm_c = np.hstack((vel_acc_norm_c, goal_c_dir), dtype=np.float32)
        return obs_norm_c
    
    def pred_to_endstate(self, outputs, uav_param: utils.UAVParam):
        half_hfov = uav_param.hfov * 0.5 * np.pi / 180
        half_vfov = uav_param.vfov * 0.5 * np.pi / 180

        delta_yaw = outputs[:, 0] * half_hfov
        delta_pitch = outputs[:, 1] * half_vfov
        length = outputs[:, 2] * uav_param.radio_range + uav_param.radio_range
        # print("raido: ", radio)
        endstate_x = np.cos(delta_pitch) * np.cos(delta_yaw) * length
        endstate_y = np.cos(delta_pitch) * np.sin(delta_yaw) * length
        endstate_z = np.sin(delta_pitch) * length

        endstate_p = np.stack((endstate_x, endstate_y, endstate_z), axis=1)
        endstate_vp = outputs[:, 3:6] * uav_param.vel_max
        endstate_ap = outputs[:, 6:9] * uav_param.acc_max
        loss_pred = outputs[:, 9:10]
        endstate = np.concatenate((endstate_p, endstate_vp, endstate_ap, loss_pred), axis=-1)
        return endstate, length  # [batch_size * traj_num, [xp yp zp xv yv zv xa ya za loss]] body frame
    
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
        T_WC = self.get_tf_transform(depth_msg.header.frame_id) # ned to ros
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
        depth = interpolated_image.reshape([1, 1, self.height, self.width])
        print(depth.shape)
        # 2. prepare the network input
        pos_w, vel_w, acc_w, goal_w, vel_c, acc_c, goal_c, goal_c_dir, quat_wc, R_T_BC = (
            self.prepare_model_input(odom_msg)
        )  # quat_wc [wxyz]
        pos_w = uav_pos
        obs_norm_b = self.prepare_obs(pos_w, vel_w, acc_w, goal_w, vel_c, acc_c, goal_c, goal_c_dir, quat_wc)
        # 3. network inference
        time1 = time.time()
        outputs = self.rknn.inference(inputs=[depth, obs_norm_b], data_format=["nchw", "nchw"])

        end_state = self.pred_to_endstate(outputs[0], self.uav_param)[0][:, :9]
        target_state = end_state.reshape(-1, 3)
        # transform the end_state to world frame
        quat_wc = np.array([quat_wc]).repeat(self.uav_param.traj_num * 3, axis=0)
        target_state = utils.rotate(quat_wc, target_state).reshape(-1, 3, 3)
        target_state[:, 0, :] = target_state[:, 0, :] + pos_w  # [traj_num, 3, 3]

        cur_state = np.concatenate((pos_w, vel_w, acc_w), axis=0).reshape(1, 3, 3) # [1, 3, 3]
        target_state = np.concatenate((cur_state, target_state), axis=0)  # [traj_num + 1, 3, 3]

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
            control_msg.position.z = self.uav_param.takeoff_height
            self.cmd_pub.publish(control_msg)
            self.takeoff = True
            return
        if self.ctrl_time is None or self.traj_id >= self.uav_param.traj_num:
            return
        if self.arrived:
            self.desire_init = False  # ready for next rollout
            return
        with self.lock:  # Python3.8: threads are scheduled using time slices, add the lock to ensure safety and publish frequency
            self.ctrl_time += self.ctrl_dt * self.uav_param.vel_scale
            if self.ctrl_time > self.uav_param.segment_time:
                self.traj_id += 1
                self.ctrl_time = 0.0
                if self.traj_id >= self.uav_param.traj_num:
                    return
            control_msg = PositionCommand()
            control_msg.header.stamp = rospy.Time.now()
            control_msg.trajectory_flag = control_msg.TRAJECTORY_STATUS_READY
            # get position x/y/z
            control_msg.position.x = self.optimal_poly_x[self.traj_id].get_position(
                self.ctrl_time
            )
            control_msg.position.y = self.optimal_poly_y[self.traj_id].get_position(
                self.ctrl_time
            )
            control_msg.position.z = self.optimal_poly_z[self.traj_id].get_position(
                self.ctrl_time
            )
            # get velocity x/y/z
            control_msg.velocity.x = (
                self.optimal_poly_x[self.traj_id].get_velocity(self.ctrl_time)
                * self.uav_param.vel_scale
            )
            control_msg.velocity.y = (
                self.optimal_poly_y[self.traj_id].get_velocity(self.ctrl_time)
                * self.uav_param.vel_scale
            )
            control_msg.velocity.z = (
                self.optimal_poly_z[self.traj_id].get_velocity(self.ctrl_time)
                * self.uav_param.vel_scale
            )
            # get acceleration x/y/z
            control_msg.acceleration.x = (
                self.optimal_poly_x[self.traj_id].get_acceleration(self.ctrl_time)
                * self.uav_param.vel_scale
                * self.uav_param.vel_scale
            )
            control_msg.acceleration.y = (
                self.optimal_poly_y[self.traj_id].get_acceleration(self.ctrl_time)
                * self.uav_param.vel_scale
                * self.uav_param.vel_scale
            )
            control_msg.acceleration.z = (
                self.optimal_poly_z[self.traj_id].get_acceleration(self.ctrl_time)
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
            yaw, yaw_dot = utils.calculate_yaw(
                self.desire_vel, goal_dir, self.last_yaw, self.ctrl_dt
            )
            self.last_yaw = yaw
            control_msg.yaw = yaw
            control_msg.yaw_dot = yaw_dot
            self.cmd_pub.publish(control_msg)
            self.desire_init = True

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
    all_args = utils.load_config("results/20250816_031728/all_args.json")
    all_args.ckpt_path = "src/Policy/Aeroseek/ckpts/20250816_031728.onnx"
    # Initialize Net
    aeroseek = AeroseekNet(config=all_args)


if __name__ == "__main__":
    main()
