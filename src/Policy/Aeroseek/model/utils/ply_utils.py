import json
import logging
import os
import struct
import re
import pickle
from tqdm import tqdm
import numpy as np
import open3d as o3d
import colorama

colorama.init(autoreset=True)

def open_ply_files(file_name):
    pcd = o3d.io.read_point_cloud(file_name)
    return np.asarray(pcd.points, dtype=np.float32)

def write_ply_binary(filename, points):
    with open(filename, "wb") as f:
        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {len(points)}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "end_header\n"
        )
        f.write(header.encode("utf-8"))
        for p in points:
            f.write(struct.pack("<fff", *p))


def voxel_down_sample(points, voxel_size):
    points = points.voxel_down_sample(voxel_size)
    return points


def refine_point_cloud(points, voxel_size=0.2):
    points = points.remove_non_finite_points()
    points = points.remove_duplicated_points()
    points = voxel_down_sample(points, voxel_size)
    return points


def get_ply_info(file_path):
    pcd = o3d.io.read_point_cloud(file_path)
    points = np.asarray(pcd.points)
    x_min, y_min, z_min = np.min(points, axis=0)
    x_max, y_max, z_max = np.max(points, axis=0)
    print(f"x_min:{x_min} y_min:{y_min} z_min:{z_min}")
    print(f"x_max:{x_max} y_max:{y_max} z_max:{z_max}")


def wipe_out_point_cloud(
    input_path, output_path, x_min, x_max, y_min, y_max, refine=True
):
    start_point = np.array([x_min, y_min, -9999])
    end_point = np.array([x_max, y_max, 9999])

    ply_files = [
        filename for filename in os.listdir(input_path) if filename.endswith(".ply")
    ]

    for filename in tqdm(ply_files, desc="Processing .ply files"):
        file_path = os.path.join(input_path, filename)
        pcd = o3d.io.read_point_cloud(file_path)
        if refine:
            pcd = refine_point_cloud(pcd)

        points = np.asarray(pcd.points)
        in_box_mask = np.all((points >= start_point) & (points <= end_point), axis=1)
        filtered_points = points[in_box_mask]
        filtered_pcd = o3d.geometry.PointCloud()
        filtered_pcd.points = o3d.utility.Vector3dVector(filtered_points)

        output_file = os.path.join(output_path, filename)
        write_ply_binary(output_file, filtered_points)

if __name__ == "__main__":
    file_name = "output_flipped.ply_0.2_ros_binary.ply"
    input_path = "/mnt/c/Users/HITSZ/Desktop/Airsim_Datasets/0"
    output_path = "/mnt/c/Users/HITSZ/Desktop/Airsim_Datasets/0"
    get_ply_info(os.path.join(input_path, file_name))
    wipe_out_point_cloud(input_path, output_path,x_min=-50, x_max=50, y_min=-50, y_max=50, refine=False)
