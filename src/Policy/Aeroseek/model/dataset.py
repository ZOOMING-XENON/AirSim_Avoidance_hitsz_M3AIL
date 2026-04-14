import os
import cv2
import math
import time
import torch
import numpy as np
import open3d as o3d
from ruamel.yaml import YAML
from types import SimpleNamespace
from torch.utils.data import Dataset, DataLoader
from scipy.spatial.transform import Rotation as R

from Aeroseek.model.utils import utils


class Aeroseek_Dataset(Dataset):
    def __init__(self, cfg):
        super().__init__()
        scale = 1
        self.pre_load = cfg.pre_load
        self.width = scale * cfg.img_width
        self.height = scale * cfg.img_height
        self.v_max = cfg.vel_max
        multiple_ = 0.5 * cfg.vel_max
        v_des = multiple_ * cfg.vx_mean_unit
        self.vx_lognorm_mean = np.log(self.v_max - v_des)
        self.vx_logmorm_sigma = np.log(np.sqrt(v_des))

        self.v_mean = multiple_ * np.array(
            [cfg.vx_mean_unit, cfg.vy_mean_unit, cfg.vz_mean_unit]
        ) # zeros
        self.v_var = (
            multiple_
            * multiple_
            * np.array([cfg.vx_var_unit, cfg.vy_var_unit, cfg.vz_var_unit])
        )
        self.a_mean = (
            multiple_
            * multiple_
            * np.array([cfg.ax_mean_unit, cfg.ay_mean_unit, cfg.az_mean_unit])
        ) # zeros
        self.a_var = (
            multiple_
            * multiple_
            * multiple_
            * multiple_
            * np.array([cfg.ax_var_unit, cfg.ay_var_unit, cfg.az_var_unit])
        )
        print(
            f"v_mean: {self.v_mean}, v_var: {np.sqrt(self.v_var)}, a_mean: {self.a_mean}, a_var: {np.sqrt(self.a_var)}"
        )
        self.data_dir = cfg.dataset_path
        print(f"Loading dataset from {self.data_dir}, it may take a while...")
        self.positions = np.empty((0, 3))
        self.quaternions = np.empty((0, 4))

        self.file_folder = [
            file_folder
            for file_folder in os.listdir(self.data_dir)
            if os.path.isdir(os.path.join(self.data_dir, file_folder))
        ]
        self.file_names = []
        self.imgs_list = None
        self.map_id = np.empty((0, 1), dtype=np.int32)
        for file_folder in self.file_folder:
            file_names = [
                filename
                for filename in os.listdir(os.path.join(self.data_dir, file_folder))
                if os.path.splitext(filename)[1] == ".tif"
            ]
            file_names.sort(key=lambda x: int(x.split(".")[0]))  # sort by filename
            file_names = [
                os.path.join(file_folder, filename) for filename in file_names
            ]
            self.file_names.extend(file_names)
            self.map_id = np.vstack(
                (self.map_id, np.full((len(file_names), 1), int(file_folder)))
            )
            label_path = self.data_dir + "/" + file_folder + "/imgs_info.npy"
            labels = np.load(label_path)
            for i in range(labels.shape[0]):
                labels[i, :] = self.transform2ros(labels[i, :])
            self.positions = np.vstack((self.positions, labels[:, :3]))
            self.quaternions = np.vstack((self.quaternions, labels[:, 3:]))

        print(f"Found {len(self.file_folder)} folders, total {len(self.map_id)} images")
        if self.pre_load:
            self.imgs_list = [
                cv2.imread(self.data_dir + "/" + filename, cv2.IMREAD_UNCHANGED).astype(np.float32)
                for filename in self.file_names
            ]
        # load the imgs info (pos and quat)
        print(f"Dataset load {len(self.file_names)} imgs")

    def __len__(self):
        return len(self.file_names)

    def __getitem__(self, item):
        if self.pre_load:
            depth_img = self.imgs_list[item]
        else:
            depth_img = cv2.imread(
                self.data_dir + "/" + self.file_names[item], cv2.IMREAD_UNCHANGED
            ).astype(np.float32)
        if depth_img.shape[-2] != self.height or depth_img.shape[-1] != self.width:
            # print("Dataset reshaped")
            depth_img = cv2.resize(
                depth_img, (self.width, self.height), interpolation=cv2.INTER_NEAREST
            )  # OpenCV and NumPy is Dif

        if len(depth_img.shape) == 2:
            depth_img = np.expand_dims(depth_img, axis=0)
        vel, acc = self._get_random_state() # without norm
        # generate random goal in front of the quadrotor.
        q_wxyz = self.quaternions[item, :]  # q: wxyz
        R_WB = R.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]])
        euler_angles = R_WB.as_euler("ZYX", degrees=False)  # [yaw(z) pitch(y) roll(x)]
        R_wB = R.from_euler("ZYX", [0, euler_angles[1], euler_angles[2]], degrees=False)
        goal_w = np.random.randn(3) + np.array([3, 0, 0])
        goal_b = R_wB.inv().apply(goal_w)

        goal_dist = np.linalg.norm(goal_b)
        goal_b_dir = goal_b / goal_dist
        random_obs = np.hstack((vel, acc, goal_b_dir))
        map_id = self.map_id[item, 0]
        return {
            "depth": depth_img,
            "pos": self.positions[item, :],  # world frame
            "quat": self.quaternions[item, :],  # R_wb
            "obs": random_obs,  # in body frame
            "map_id": map_id,
        }

    def _get_random_state(self):
        vel = self.v_mean + np.sqrt(self.v_var) * np.random.randn(3)
        acc = self.a_mean + np.sqrt(self.a_var) * np.random.randn(3)
        right_skewed_vx = -1
        while right_skewed_vx < 0:
            right_skewed_vx = np.random.lognormal(
                mean=self.vx_lognorm_mean, sigma=self.vx_logmorm_sigma, size=None
            )
            right_skewed_vx = (
                -right_skewed_vx + self.v_max + 0.2
            )  # +0.2 to ensure v_max can be sampled
        vel[0] = right_skewed_vx
        # distribution of vx is visualized in docs/distribution_of_sampled_velocity.png (v_max=6)
        return vel, acc

    def transform2ros(self, state):
        position = state[:3]  # xyz
        quaternion = state[3:]  # wxyz
        R_rw = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
        position = np.dot(R_rw, position)
        quaternion = [quaternion[1], quaternion[2], quaternion[3], quaternion[0]]
        quaternion = R.from_quat(quaternion).as_matrix()
        quaternion_ros = R.from_matrix(R_rw @ quaternion @ R_rw.T).as_quat()
        state = [
            position[0],
            position[1],
            position[2],
            quaternion_ros[3],
            quaternion_ros[0],
            quaternion_ros[1],
            quaternion_ros[2],
        ]
        return state


if __name__ == "__main__":
    config_path = "src/Policy/Aeroseek/config/config.yaml"
    config = utils.load_config_with_ruamel(config_path)
    data_loader = DataLoader(
        Aeroseek_Dataset(config), batch_size=1, shuffle=True, num_workers=12
    )
    item = next(iter(data_loader))
    depth = item["depth"].squeeze()
    print(depth.shape)
    cv2.imshow("win", depth.numpy())
    cv2.waitKey(0)
    # print(item["depth"].shape, item["pos"].shape, item["quat"].shape)
    # use to test the dataset
    # pointclouds = []
    # for i, data in enumerate(data_loader):
    #     depth = data["depth"]
    #     pos = data["pos"]
    #     quat = data["quat"]
    #     if i > 1000:
    #         break
    #     depth = depth[0][0].numpy()
    #     pos = pos[0].numpy()
    #     quat = quat[0].numpy()
    #     img = depth.astype(np.float32)
    #     img = img * 20
    #     height = img.shape[0]
    #     width = img.shape[1]
    #     fx = (width * 0.5) / math.tan(np.deg2rad(90) * 0.5)
    #     cx = width / 2
    #     cy = height / 2
    #     pointcloud = []
    #     for v in range(height):
    #         for u in range(width):
    #             d = img[v, u]
    #             if math.isnan(d) or d <= 0.001 or d > 19.0:
    #                 continue
    #             x = d
    #             y = (u - cx) * d / fx
    #             z = (v - cy) * d / fx
    #             pointcloud.append([x, -y, -z])
    #     quat = [quat[1], quat[2], quat[3], quat[0]]
    #     r_wb = R.from_quat(quat).as_matrix()
    #     pointcloud = np.array(pointcloud, dtype=np.float32).transpose()
    #     pointcloud = (r_wb @ pointcloud).T + pos
    #     pointclouds.extend(pointcloud)
    # pointclouds = np.array(pointclouds, dtype=np.float32)
    # pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(pointclouds)
    # # o3d.visualization.draw_geometries([pcd])
    # o3d.io.write_point_cloud("test.ply", pcd)
