import os
import json
import glob
import torch
import shutil
import numpy as np
from ruamel.yaml import YAML
from types import SimpleNamespace
from scipy.spatial.transform import Rotation as R


def load_config(path: str):
    ext = os.path.splitext(path)[1].lower()
    if ext in [".yaml", ".yml"]:
        return load_config_with_ruamel(path)
    elif ext == ".json":
        return load_config_with_json(path)
    else:
        raise ValueError(f"Unsupported config format: {ext}")


def load_config_with_ruamel(path: str):
    yaml = YAML(typ="safe")
    with open(path, "r") as f:
        config_dict = yaml.load(f)
    return SimpleNamespace(**config_dict)


def load_config_with_json(path: str):
    with open(path, "r") as f:
        config_dict = json.load(f)
    return SimpleNamespace(**config_dict)


def namespace_to_dict(ns):
    if isinstance(ns, SimpleNamespace):
        return {k: namespace_to_dict(v) for k, v in vars(ns).items()}
    elif isinstance(ns, dict):
        return {k: namespace_to_dict(v) for k, v in ns.items()}
    else:
        return ns


def save_all_args(args, output_dir):
    output_file_name = os.path.join(output_dir, "all_args.json")
    with open(output_file_name, "w") as f:
        json.dump(namespace_to_dict(args), f, indent=4)

    src_dir = "src/Policy/Aeroseek/model"
    if src_dir is not None and os.path.isdir(src_dir):
        model_dir = os.path.join(output_dir, "model")
        os.makedirs(model_dir, exist_ok=True)
        py_files = glob.glob(os.path.join(src_dir, "*.py"))
        for fpath in py_files:
            shutil.copy(fpath, model_dir)


class UAVParam:
    def __init__(self, cfg):
        self.cfg = cfg
        self.traj_num = self.cfg.traj_num
        self.waypoints_num = self.cfg.waypoints_num

        self.hfov = self.cfg.horizon_camera_fov
        self.vfov = self.cfg.vertical_camera_fov
        self.length_dis = self.cfg.length_dis
        self.goal_length = self.cfg.goal_length

        self.segment_time = self.length_dis[-1] * 2 / self.cfg.vel_max
        self.vel_max = self.cfg.vel_max
        self.acc_max = self.vel_max / self.segment_time
        self.vel_scale = getattr(self.cfg, "vel_scale", 1.0)

        self.camera_pitch = self.cfg.camera_pitch
        self.camera_scale = self.cfg.camera_scale
        self.camera_x_offset = self.cfg.camera_x_offset / self.camera_scale
        self.camera_y_offset = self.cfg.camera_y_offset / self.camera_scale
        self.camera_z_offset = self.cfg.camera_z_offset / self.camera_scale
        #
        self.depth_desired_rate = getattr(self.cfg, "depth_desired_rate", 15.0)
        self.takeoff_height = getattr(self.cfg, "takeoff_height", 2.0)
        self.goal_height = getattr(self.cfg, "goal_height", 2.0)
        self.goal_threshold = getattr(self.cfg, "goal_threshold", 4.0)

    def normalize_obs(self, obs):
        vel_normlized = obs[:, 0:3] / self.vel_max
        acc_normlized = obs[:, 3:6] / self.acc_max
        if isinstance(obs, np.ndarray):
            return np.hstack((vel_normlized, acc_normlized, obs[:, 6:]))
        elif isinstance(obs, torch.Tensor):
            return torch.hstack((vel_normlized, acc_normlized, obs[:, 6:]))

    def get_r_t_bc(self):  # in world ros frame
        T_BC = np.array(
            [self.camera_x_offset, self.camera_y_offset, self.camera_z_offset],
            dtype=np.float32,
        )
        R_BC = R.from_euler("ZYX", [0, 0, 0], degrees=True).as_matrix()
        R_T_BC = np.zeros((4, 4), dtype=np.float32)
        R_T_BC[:3, :3] = R_BC
        R_T_BC[:3, 3] = T_BC
        R_T_BC[3, 3] = 1
        return R_BC, T_BC, R_T_BC


def calculate_yaw(vel_dir, goal_dir, last_yaw_, dt, max_yaw_rate=0.2):
    YAW_DOT_MAX_PER_SEC = max_yaw_rate * np.pi
    # Normalize direction of velocity
    vel_dir = vel_dir / (np.linalg.norm(vel_dir) + 1e-5)

    # Direction of goal
    goal_dist = np.linalg.norm(goal_dir)
    goal_dir = goal_dir / (goal_dist + 1e-5)  # Prevent division by zero

    # Desired direction
    dir_des = vel_dir + goal_dir

    # Temporary yaw calculation
    yaw_temp = np.arctan2(dir_des[1], dir_des[0]) if goal_dist > 0.2 else last_yaw_
    max_yaw_change = YAW_DOT_MAX_PER_SEC * dt

    # Initialize yaw and yawdot
    yaw = last_yaw_
    yawdot = 0

    # Logic for yaw adjustment
    if yaw_temp - last_yaw_ > np.pi:
        if yaw_temp - last_yaw_ - 2 * np.pi < -max_yaw_change:
            yaw = last_yaw_ - max_yaw_change
            if yaw < -np.pi:
                yaw += 2 * np.pi
            yawdot = -YAW_DOT_MAX_PER_SEC
        else:
            yaw = yaw_temp
            if yaw - last_yaw_ > np.pi:
                yawdot = -YAW_DOT_MAX_PER_SEC
            else:
                yawdot = (yaw_temp - last_yaw_) / dt
    elif yaw_temp - last_yaw_ < -np.pi:
        if yaw_temp - last_yaw_ + 2 * np.pi > max_yaw_change:
            yaw = last_yaw_ + max_yaw_change
            if yaw > np.pi:
                yaw -= 2 * np.pi
            yawdot = YAW_DOT_MAX_PER_SEC
        else:
            yaw = yaw_temp
            if yaw - last_yaw_ < -np.pi:
                yawdot = YAW_DOT_MAX_PER_SEC
            else:
                yawdot = (yaw_temp - last_yaw_) / dt
    else:
        if yaw_temp - last_yaw_ < -max_yaw_change:
            yaw = last_yaw_ - max_yaw_change
            if yaw < -np.pi:
                yaw += 2 * np.pi
            yawdot = -YAW_DOT_MAX_PER_SEC
        elif yaw_temp - last_yaw_ > max_yaw_change:
            yaw = last_yaw_ + max_yaw_change
            if yaw > np.pi:
                yaw -= 2 * np.pi
            yawdot = YAW_DOT_MAX_PER_SEC
        else:
            yaw = yaw_temp
            if yaw - last_yaw_ > np.pi:
                yawdot = -YAW_DOT_MAX_PER_SEC
            elif yaw - last_yaw_ < -np.pi:
                yawdot = YAW_DOT_MAX_PER_SEC
            else:
                yawdot = (yaw_temp - last_yaw_) / dt

    return yaw, yawdot


"""
From body to world
p_w = Rwb * p_b + t_w
"""


def rotate(q_wb, pos_b):  # quat: wxzy
    # q_wb(wxyz): numpy, pos_b: numpy or tensor
    if isinstance(pos_b, torch.Tensor):
        pos_w = torch.zeros_like(pos_b).to(pos_b)
        if q_wb.ndim == 1:
            Rotation_wb = R.from_quat([q_wb[1], q_wb[2], q_wb[3], q_wb[0]])  # xyzw
            R_matrix = torch.tensor(Rotation_wb.as_matrix()).to(pos_b)
            pos_w[:] = torch.matmul(R_matrix, pos_b[:])
        else:
            for i in range(0, q_wb.shape[0]):
                Rotation_wb = R.from_quat(
                    [q_wb[i, 1], q_wb[i, 2], q_wb[i, 3], q_wb[i, 0]]
                )  # xyzw
                R_matrix = torch.tensor(Rotation_wb.as_matrix()).to(pos_b)
                pos_w[i, :] = torch.matmul(R_matrix, pos_b[i, :])
        return pos_w
    if isinstance(pos_b, np.ndarray):
        pos_w = np.zeros_like(pos_b)
        if q_wb.ndim == 1:
            Rotation_wb = R.from_quat([q_wb[1], q_wb[2], q_wb[3], q_wb[0]])  # xyzw
            pos_w[:] = np.dot(Rotation_wb.as_matrix(), pos_b[:])
        else:
            for i in range(0, q_wb.shape[0]):
                Rotation_wb = R.from_quat(
                    [q_wb[i, 1], q_wb[i, 2], q_wb[i, 3], q_wb[i, 0]]
                )  # xyzw
                pos_w[i, :] = np.dot(Rotation_wb.as_matrix(), pos_b[i, :])
        return pos_w


def transform(q_wb, tw, pos_b):
    # q_wb(wxyz): numpy, tw: numpy, pos_b: numpy or tensor
    if not isinstance(q_wb, np.ndarray):
        raise TypeError("q_wb should be numpy array")
    if not type(tw) == type(pos_b):
        raise TypeError("pos_b or tw should be same")
    pos_w = rotate(q_wb, pos_b)
    return pos_w + tw


"""
From world to body
p_b = Rbw * (p_w - t_w)
"""


def rotate_inv(q_wb, pos_w):  # quat: wxzy
    pos_b = np.zeros_like(pos_w)
    if q_wb.ndim == 1:
        Rotation_bw = R.from_quat([-q_wb[1], -q_wb[2], -q_wb[3], q_wb[0]])  # xyzw
        pos_b[:] = np.dot(Rotation_bw.as_matrix(), pos_w[:])
    else:
        for i in range(0, q_wb.shape[0]):
            Rotation_bw = R.from_quat(
                [-q_wb[i, 1], -q_wb[i, 2], -q_wb[i, 3], q_wb[i, 0]]
            )  # xyzw
            pos_b[i, :] = np.dot(Rotation_bw.as_matrix(), pos_w[i, :])
    return pos_b


def transform_inv(q_wb, tw, pos_w):
    pos_b = rotate_inv(q_wb, pos_w - tw)
    return pos_b


# five polynomial trajectory
class Poly5Solver:
    def __init__(self, pos0, vel0, acc0, pos1, vel1, acc1, Tf):
        """5-th order polynomial at each Axis"""
        State_Mat = np.array([pos0, vel0, acc0, pos1, vel1, acc1])
        t = Tf
        self.total_time = Tf
        Coef_inv = np.array(
            [
                [1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 0],
                [0, 0, 1 / 2, 0, 0, 0],
                [
                    -10 / t**3,
                    -6 / t**2,
                    -3 / (2 * t),
                    10 / t**3,
                    -4 / t**2,
                    1 / (2 * t),
                ],
                [15 / t**4, 8 / t**3, 3 / (2 * t**2), -15 / t**4, 7 / t**3, -1 / t**2],
                [
                    -6 / t**5,
                    -3 / t**4,
                    -1 / (2 * t**3),
                    6 / t**5,
                    -3 / t**4,
                    1 / (2 * t**3),
                ],
            ]
        )
        self.A = np.dot(Coef_inv, State_Mat)

    def get_snap(self, t):
        """Return the scalar jerk at time t."""
        return 24 * self.A[4] + 120 * self.A[5] * t

    def get_jerk(self, t):
        """Return the scalar jerk at time t."""
        return 6 * self.A[3] + 24 * self.A[4] * t + 60 * self.A[5] * t * t

    def get_acceleration(self, t):
        """Return the scalar acceleration at time t."""
        return (
            2 * self.A[2]
            + 6 * self.A[3] * t
            + 12 * self.A[4] * t * t
            + 20 * self.A[5] * t * t * t
        )

    def get_velocity(self, t):
        """Return the scalar velocity at time t."""
        return (
            self.A[1]
            + 2 * self.A[2] * t
            + 3 * self.A[3] * t * t
            + 4 * self.A[4] * t * t * t
            + 5 * self.A[5] * t * t * t * t
        )

    def get_position(self, t):
        """Return the scalar position at time t."""
        return (
            self.A[0]
            + self.A[1] * t
            + self.A[2] * t * t
            + self.A[3] * t * t * t
            + self.A[4] * t * t * t * t
            + self.A[5] * t * t * t * t * t
        )

class Poly7Solver:
    def __init__(self, p0, v0, a0, p_via, v_via, pf, vf, af, t_via, Tf):
        """
        Solver for a 7th-order polynomial trajectory.
        The trajectory is defined by 8 constraints:
        - Start state: p0, v0, a0
        - Via-point state: p_via, v_via at t_via
        - Final state: pf, vf, af at Tf
        """
        self.total_time = Tf
        self.via_time = t_via
        
        # We need to solve the linear system M * A = S for the coefficients A
        # where A = [a0, a1, a2, a3, a4, a5, a6, a7]^T
        
        # Construct the State vector S
        S = np.array([p0, v0, a0, p_via, v_via, pf, vf, af])
        
        # Construct the mapping matrix M
        M = np.zeros((8, 8))
        
        # Derivatives of p(t) = a0 + a1*t + a2*t^2 + ...
        # p(t) = [1, t, t^2, t^3, t^4, t^5, t^6, t^7] * A
        # v(t) = [0, 1, 2t, 3t^2, 4t^3, 5t^4, 6t^5, 7t^6] * A
        # a(t) = [0, 0, 2, 6t, 12t^2, 20t^3, 30t^4, 42t^5] * A

        # t = 0 (Start conditions)
        M[0, :] = [1, 0, 0, 0, 0, 0, 0, 0]  # p(0)
        M[1, :] = [0, 1, 0, 0, 0, 0, 0, 0]  # v(0)
        M[2, :] = [0, 0, 2, 0, 0, 0, 0, 0]  # a(0)

        # t = t_via (Via-point conditions)
        M[3, :] = [t_via**i for i in range(8)]  # p(t_via)
        M[4, :] = [i * t_via**(i-1) if i > 0 else 0 for i in range(8)]  # v(t_via)

        # t = Tf (Final conditions)
        M[5, :] = [Tf**i for i in range(8)]  # p(Tf)
        M[6, :] = [i * Tf**(i-1) if i > 0 else 0 for i in range(8)]  # v(Tf)
        M[7, :] = [i * (i-1) * Tf**(i-2) if i > 1 else 0 for i in range(8)] # a(Tf)
        
        # Solve for the coefficients A
        self.A = np.linalg.solve(M, S) # [8, 1]

    def get_derivatives(self, t, order):
        """A general function to get any derivative."""
        t_vec = np.array([t**i for i in range(8)]) # [1, t, t^2, ...]
        
        coeffs = self.A.copy()
        
        for _ in range(order):
            # Differentiate the coefficients
            new_coeffs = np.zeros_like(coeffs)
            for i in range(1, len(coeffs)):
                new_coeffs[i-1] = coeffs[i] * i
            coeffs = new_coeffs
            
        return np.dot(coeffs, t_vec)

    def get_position(self, t):
        """Return the scalar position at time t."""
        # Vectorized implementation for efficiency
        t = np.asarray(t)
        powers = np.arange(8)
        t_powers = t.reshape(-1, 1) ** powers.reshape(1, -1) # Broadcasting
        return (t_powers @ self.A).squeeze()
    
    def get_velocity(self, t):
        """Return the scalar velocity at time t."""
        return self.get_derivatives(t, 1)

    def get_acceleration(self, t):
        """Return the scalar acceleration at time t."""
        return self.get_derivatives(t, 2)

    def get_jerk(self, t):
        """Return the scalar jerk at time t."""
        return self.get_derivatives(t, 3)

    def get_snap(self, t):
        """Return the scalar snap at time t."""
        return self.get_derivatives(t, 4)

    def get_crackle(self, t):
        """Return the scalar crackle at time t."""
        return self.get_derivatives(t, 5)

def calcu_poly5_detail(
    poly5_x: Poly5Solver, poly5_y: Poly5Solver, poly5_z: Poly5Solver, dt: float
):
    total_length = 0
    total_time = np.min([poly5_x.total_time, poly5_y.total_time, poly5_z.total_time])
    start_pos = np.array(
        [
            poly5_x.get_position(0),
            poly5_y.get_position(0),
            poly5_z.get_position(0),
        ]
    )
    now_time = dt
    vel_mean = []
    acc_mean = []
    while now_time < total_time:
        now_pos = np.array(
            [
                poly5_x.get_position(now_time),
                poly5_y.get_position(now_time),
                poly5_z.get_position(now_time),
            ]
        )
        now_vel = np.array(
            [
                poly5_x.get_velocity(now_time),
                poly5_y.get_velocity(now_time),
                poly5_z.get_velocity(now_time),
            ]
        )
        now_acc = np.array(
            [
                poly5_x.get_acceleration(now_time),
                poly5_y.get_acceleration(now_time),
                poly5_z.get_acceleration(now_time),
            ]
        )
        now_vel_norm = np.linalg.norm(now_vel)
        now_acc_norm = np.linalg.norm(now_acc)
        vel_mean.append(now_vel_norm)
        acc_mean.append(now_acc_norm)
        segment = now_pos - start_pos
        total_length += np.linalg.norm(segment)
        start_pos = now_pos
        now_time += dt

    return (
        total_length,
        np.array(vel_mean).mean(axis=0),
        np.array(acc_mean).mean(axis=0),
    )


if __name__ == "__main__":
    # q_wb = torch.tensor([0, -1, 0, 0]).expand(3, -1)
    # pos = torch.randn(3, 3)
    # print(pos)
    # ans = rotate(q_wb, pos)
    # print(ans)
    all_args = load_config_with_ruamel("src/Policy/Aeroseek/config/config.yaml")
    uav_param = UAVParam(all_args)
    r = uav_param.get_r_t_bc()
