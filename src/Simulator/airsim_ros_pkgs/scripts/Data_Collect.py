import os
import cv2
import json
import glob
import math
import time
import numpy as np
import open3d as o3d
from tqdm import tqdm
from pathlib import Path
import cosysairsim as airsim
from typing import List, Tuple, Optional


class AirsimDateCollector:
    def __init__(
        self,
        camera_name="front_center",
        x_range=(-50, 50),
        y_range=(-50, 50),
        grid_step=1,
        save_path="./Datasets",
    ):
        self.client = airsim.ComputerVisionClient(ip="192.168.144.1")
        self.client.confirmConnection()
        self.camera_name = camera_name
        self.hfov = np.deg2rad(self.client.simGetCameraInfo(self.camera_name).fov)
        self.x_range = x_range
        self.y_range = y_range
        self.grid_step = grid_step

    def get_image_data(self) -> Tuple[np.ndarray, airsim.ImageResponse]:
        image_requests = [
            airsim.ImageRequest(
                self.camera_name, airsim.ImageType.DepthPlanar, True, False
            ),
        ]
        responses = self.client.simGetImages(image_requests)
        response = responses[0]
        depth_img = np.array(response.image_data_float, dtype=np.float32).reshape(
            response.height, response.width
        )
        return depth_img, response

    def project_depth(self, depth_img: np.ndarray, response: airsim.ImageResponse):
        max_depth = 40
        width = response.width
        height = response.height
        fx = (width * 0.5) / math.tan(self.hfov * 0.5)
        cx = width / 2
        cy = height / 2
        pointcloud = []

        for v in range(height):
            for u in range(width):
                d = depth_img[v, u]
                if math.isnan(d) or d <= 0.001 or d > max_depth:
                    continue
                x = d
                y = (u - cx) * d / fx
                z = (v - cy) * d / fx
                pointcloud.append([x, -y, -z])

        pointcloud = np.array(pointcloud, dtype=np.float32)
        return pointcloud

    def euler_to_quaternion(
        self, yaw: float, pitch: float, roll: float
    ) -> Tuple[float, float, float, float]:
        cy = math.cos(yaw * 0.5)
        sy = math.sin(yaw * 0.5)
        cp = math.cos(pitch * 0.5)
        sp = math.sin(pitch * 0.5)
        cr = math.cos(roll * 0.5)
        sr = math.sin(roll * 0.5)

        w = cy * cp * cr + sy * sp * sr
        x = cy * cp * sr - sy * sp * cr
        y = sy * cp * sr + cy * sp * cr
        z = sy * cp * cr - cy * sp * sr

        return w, x, y, z

    def set_camera_pose_from_euler(self, pos: List[float], euler_angles: List[float]):
        new_pose = airsim.Pose()

        new_pose.position.x_val = float(pos[0])
        new_pose.position.y_val = float(-pos[1])
        new_pose.position.z_val = float(-pos[2])

        w, x, y, z = self.euler_to_quaternion(
            float(euler_angles[0]), float(euler_angles[1]), float(euler_angles[2])
        )

        new_pose.orientation.w_val = w
        new_pose.orientation.x_val = x
        new_pose.orientation.y_val = y
        new_pose.orientation.z_val = z

        self.client.simSetVehiclePose(new_pose, True)

    def save_pointcloud_as_ply(self, points, filename):
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        o3d.io.write_point_cloud(filename, pcd)

    def collect_pointcloud(self, z_height):
        x_vals = np.linspace(
            self.x_range[0],
            self.x_range[1],
            int((self.x_range[1] - self.x_range[0]) / self.grid_step) + 1,
        )
        y_vals = np.linspace(
            self.y_range[0],
            self.y_range[1],
            int((self.y_range[1] - self.y_range[0]) / self.grid_step) + 1,
        )
        for y_coord in y_vals:
            yaw = 0 if y_coord % 2 == 0 else np.deg2rad(180)
            for x_coord in x_vals:
                self.set_camera_pose_from_euler([x_coord, y_coord, z_height], [yaw, 0, 0])
                depth_img, response = self.get_image_data()
                pointcloud = self.project_depth(depth_img, response)
                self.save_pointcloud_as_ply(pointcloud, "1.ply")


def main():
    collector = AirsimDateCollector()
    collector.collect_pointcloud(2)


if __name__ == "__main__":
    main()
