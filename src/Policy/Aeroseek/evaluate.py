import math
import time
import torch
import numpy as np
import open3d as o3d
from ruamel.yaml import YAML
from torch.utils.data import DataLoader
from scipy.spatial.transform import Rotation as R

import Aeroseek.model.utils.utils as utils
from Aeroseek.model.dataset import Aeroseek_Dataset
from Aeroseek.model.vit_model import load_model, Aeroseek


class AeroseekNet:
    def __init__(self, config, dataset: Aeroseek_Dataset, model: Aeroseek, device: str):
        # init params
        self.dataset = dataset
        self.width = self.dataset.width
        self.height = self.dataset.height
        self.dataloader = DataLoader(
            self.dataset, batch_size=1, shuffle=True, num_workers=12
        )
        # init model
        self.config = config
        self.model = model
        self.device = device
        self.uav_param = utils.UAVParam(self.config)
        torch.set_grad_enabled(False)
        print("AeroseekNet Ready!")

    def project_depth(self, depth, pos, quat):
        img = depth.astype(np.float32)
        img = img * 20
        height = img.shape[0]
        width = img.shape[1]
        fx = (width * 0.5) / math.tan(np.deg2rad(90) * 0.5)
        cx = width / 2
        cy = height / 2
        pointcloud = []
        for v in range(height):
            for u in range(width):
                d = img[v, u]
                if math.isnan(d) or d <= 0.001 or d > 19.0:
                    continue
                x = d
                y = (u - cx) * d / fx
                z = (v - cy) * d / fx
                pointcloud.append([x, -y, -z])
        quat = [quat[1], quat[2], quat[3], quat[0]]
        r_wb = R.from_quat(quat).as_matrix()
        pointcloud = np.array(pointcloud, dtype=np.float32).transpose()
        pointcloud = (r_wb @ pointcloud).T + pos
        return np.array(pointcloud, dtype=np.float32)

    def project_traj(self):
        positions = []
        for t in np.linspace(0, self.uav_param.segment_time, 1000):
            pos_x = self.optimal_poly_x.get_position(t)
            pos_y = self.optimal_poly_y.get_position(t)
            pos_z = self.optimal_poly_z.get_position(t)
            pos = [pos_x, pos_y, pos_z]
            positions.append(pos)
        return np.array(positions, dtype=np.float32)

    def generate_ply(self, depth_points, traj_points, goal_points, save_path="output.ply"):
        print(depth_points.shape, traj_points.shape, goal_points.shape)
        all_points = np.vstack([depth_points, traj_points, goal_points])
        depth_colors = np.tile(np.array([[0, 1, 0]]), (depth_points.shape[0], 1))  # green
        traj_colors = np.tile(np.array([[1, 0, 0]]), (traj_points.shape[0], 1))  # red
        goal_colors = np.array([[0, 0, 1]]) # blue
        all_colors = np.vstack([depth_colors, traj_colors, goal_colors])
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(all_points)
        pcd.colors = o3d.utility.Vector3dVector(all_colors)  # 颜色范围是 [0,1]
        o3d.io.write_point_cloud(save_path, pcd)

    def main_process(self):
        for i, inputs in enumerate(self.dataloader):
            file_name = f"{i}.ply"
            depth = inputs["depth"][0][0].numpy()
            pos = inputs["pos"][0].cpu().numpy()
            quat = inputs["quat"][0].cpu().numpy()
            vel = inputs["obs"][0].cpu().numpy()[:3]
            acc = inputs["obs"][0].cpu().numpy()[3:6]
            cur_goal_b = inputs["obs"][0].detach().cpu().to(torch.float32).numpy()[6:]
            goal_point = utils.transform(quat, pos, cur_goal_b * self.uav_param.goal_length)
            depth_points = self.project_depth(depth, pos, quat)
            for k, v in inputs.items():
                inputs[k] = v.to(self.device).to(torch.float)
            inputs["obs"] = self.uav_param.normalize_obs(inputs["obs"])
            outputs = self.model(**inputs)
            outputs = self.model.pred_to_endstate(outputs, self.uav_param)
            target_state = outputs.reshape(3, 3).cpu().numpy()
            quat_wb = quat
            quat_wb = [quat_wb[1], quat_wb[2], quat_wb[3], quat_wb[0]]  # xyzw
            R_wb = R.from_quat(quat_wb).as_matrix()
            target_state = np.matmul(R_wb, target_state).T
            target_pos = target_state[0] + pos
            target_vel = target_state[1]
            target_acc = target_state[2]
            print(target_pos, pos)
            self.optimal_poly_x = utils.Poly5Solver(
                pos[0],
                vel[0],
                acc[0],
                target_pos[0],
                target_vel[0],
                target_acc[0],
                self.uav_param.segment_time,
            )
            self.optimal_poly_y = utils.Poly5Solver(
                pos[1],
                vel[1],
                acc[1],
                target_pos[1],
                target_vel[1],
                target_acc[1],
                self.uav_param.segment_time,
            )
            self.optimal_poly_z = utils.Poly5Solver(
                pos[2],
                vel[2],
                acc[2],
                target_pos[2],
                target_vel[2],
                target_acc[2],
                self.uav_param.segment_time,
            )
            traj_points = self.project_traj()
            self.generate_ply(depth_points, traj_points, goal_points=goal_point, save_path=file_name)


def main():
    # Initialize model optimizer param
    all_args = utils.load_config_with_ruamel("src/Policy/Aeroseek/config/config.yaml")
    all_args.ckpt_path = "results/20250718_160144/checkpoint-2760/model.safetensors"
    all_args.dataset_path = "/mnt/c/Users/HITSZ/Desktop/Airsim_Datasets/Datasets/test/0"
    # Load model
    model = load_model(all_args)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    # Initialize your dataset
    dataset = Aeroseek_Dataset(all_args)
    # Initialize Net
    aeroseek = AeroseekNet(config=all_args, model=model, dataset=dataset, device=all_args.device)
    aeroseek.main_process()


if __name__ == "__main__":
    main()
