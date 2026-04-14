import cosysairsim as airsim
import json
import math
import time
import os
from typing import List, Tuple, Optional
import cv2
import numpy as np
from pathlib import Path
import glob
from tqdm import tqdm

class AirSimCameraController:
    def __init__(self, env_name: str, camera_name: str = "front_left"):
        self.client = airsim.ComputerVisionClient()
        self.camera_name = camera_name
        self.img_cnt = 0
        self.base_folder = Path("D:/indoor") / env_name
        self.folders = {}
        self.bounds = None
        self.z_center = 0.0

    def load_bounds(self, bounds_file: str = "bounds.json") -> bool:
        """加载场景边界信息"""
                
        with open(bounds_file, "r", encoding="utf-8") as f:
            self.bounds = json.load(f)
        
        self.z_center = (self.bounds["z"][0] + self.bounds["z"][1]) / 2.0
        return True

    def connect_to_airsim(self) -> bool:
        """连接到AirSim"""
        try:
            self.client.confirmConnection()
            return True
        except:
            return False

    def create_folders_for_path(self, path_name: str):
        """为指定路径创建文件夹结构"""
        path_folder = self.base_folder / path_name
        folder_names = ["left_img", "right_img", "depth", "colored_instance", "camera"]
        self.folders = {name: str(path_folder / name) for name in folder_names}
        
        for folder_path in self.folders.values():
            Path(folder_path).mkdir(parents=True, exist_ok=True)

    def load_camera_positions_and_orientations(self, json_file_path: str) -> Tuple[List, List]:
        """从JSON文件加载相机位置和方向信息"""       
        with open(json_file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        positions = []
        orientations = []
        
        for waypoint in data["waypoints"]:
            positions.append(waypoint["position"])
            orientation = waypoint["orientation"]
            orientations.append([orientation[0], orientation[1], orientation[2]])

        return positions, orientations

    def generate_progressive_orientation(self, index: int, total_points: int, rotation_type: str = "yaw") -> List[float]:
        """根据索引生成逐渐增加的方向"""
        progress = index / max(1, total_points - 1)
        
        orientations = {
            "yaw": [progress * 2 * math.pi, 0, 0],
            "pitch": [0, progress * math.pi - math.pi / 2, 0],
            "roll": [0, 0, progress * 2 * math.pi],
            "spiral": [
                progress * 2 * math.pi,
                -math.sin(progress * 15 * math.pi) * math.pi / 10 * (0.8 if math.sin(progress * 15 * math.pi) > 0 else 1.1),
                -math.sin(progress * 15 * math.pi) * math.pi / 10
            ]
        }
        
        return orientations.get(rotation_type, orientations["yaw"])

    def adjust_orientation_with_adaptive_pitch(self, position: List[float], original_orientation: List[float]) -> List[float]:
        """对已有的orientation应用自适应pitch调整"""
        camera_z = position[2]
        pitch = original_orientation[1]
        z_min, z_max = self.bounds["z"]
        z_range = z_max - z_min

        relative_z = (camera_z - self.z_center) / (z_range / 2.0)
        relative_z = max(-1.0, min(1.0, relative_z))
        
        pitch_adjustment = relative_z * math.pi / 4
        adjusted_pitch = pitch + pitch_adjustment
        
        return [original_orientation[0], adjusted_pitch, original_orientation[2]]

    def euler_to_quaternion(self, yaw: float, pitch: float, roll: float) -> Tuple[float, float, float, float]:
        """将欧拉角转换为四元数"""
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
        """根据位置和欧拉角设置相机姿态"""
        new_pose = airsim.Pose()
        
        new_pose.position.x_val = float(pos[0])
        new_pose.position.y_val = float(pos[1])
        new_pose.position.z_val = float(pos[2])
        
        w, x, y, z = self.euler_to_quaternion(
            float(euler_angles[0]),
            float(euler_angles[1]), 
            float(euler_angles[2])
        )
        
        new_pose.orientation.w_val = w
        new_pose.orientation.x_val = x
        new_pose.orientation.y_val = y
        new_pose.orientation.z_val = z
        
        self.client.simSetVehiclePose(new_pose, True)

    def save_camera_state(self, response: airsim.ImageResponse, filename: str):
        """保存相机状态到JSON文件"""
        position = response.camera_position
        orientation = response.camera_orientation

        state_data = {
            "position": [position.x_val, position.y_val, position.z_val],
            "orientation": [orientation.w_val, orientation.x_val, orientation.y_val, orientation.z_val],
        }

        with open(filename, "w", encoding="utf-8") as file:
            json.dump(state_data, file, indent=4, ensure_ascii=False)

    def save_images(self, left_img: np.ndarray, right_img: np.ndarray, 
                   depth_img: np.ndarray, segmentation_img: np.ndarray):
        """保存所有图像数据"""
        filename = f"{self.img_cnt:06d}.png"

        cv2.imwrite(
            os.path.join(self.folders["left_img"], filename),
            cv2.cvtColor(left_img, cv2.COLOR_RGB2BGR)
        )
        cv2.imwrite(
            os.path.join(self.folders["right_img"], filename),
            cv2.cvtColor(right_img, cv2.COLOR_RGB2BGR)
        )

        depth_in_cm = np.clip((depth_img * 100.0).astype(np.uint16), 0, 65535)
        cv2.imwrite(os.path.join(self.folders["depth"], filename), depth_in_cm)

        cv2.imwrite(
            os.path.join(self.folders["colored_instance"], filename),
            cv2.cvtColor(segmentation_img, cv2.COLOR_RGB2BGR)
        )

    def get_image_data(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, airsim.ImageResponse]:
        """获取所有图像数据"""
        image_requests = [
            airsim.ImageRequest("front_left", airsim.ImageType.Scene, False, False),
            airsim.ImageRequest("front_right", airsim.ImageType.Scene, False, False),
            airsim.ImageRequest("front_left", airsim.ImageType.DepthPlanar, True, False),
            airsim.ImageRequest("front_left", airsim.ImageType.Segmentation, False, False),
        ]

        responses = self.client.simGetImages(image_requests)

        left_img = np.frombuffer(responses[0].image_data_uint8, dtype=np.uint8).reshape(
            responses[0].height, responses[0].width, 3
        )
        right_img = np.frombuffer(responses[1].image_data_uint8, dtype=np.uint8).reshape(
            responses[1].height, responses[1].width, 3
        )
        depth_img = np.array(responses[2].image_data_float, dtype=np.float32).reshape(
            responses[2].height, responses[2].width
        )
        segmentation_img = np.frombuffer(responses[3].image_data_uint8, dtype=np.uint8).reshape(
            responses[3].height, responses[3].width, 3
        )

        return left_img, right_img, depth_img, segmentation_img, responses[0]

    def collect_data_at_position(self):
        """在当前位置收集数据"""
        left_img, right_img, depth_img, segmentation_img, camera_response = self.get_image_data()
        
        self.save_images(left_img, right_img, depth_img, segmentation_img)
        
        camera_filename = f"{self.img_cnt:06d}.json"
        self.save_camera_state(
            camera_response, 
            os.path.join(self.folders["camera"], camera_filename)
        )
        
        self.img_cnt += 1

    def execute_camera_path(self, positions: List, orientations: Optional[List] = None, 
                           delay: float = 1.0, rotation_type: str = "yaw", 
                           use_adaptive_pitch: bool = False):
        """执行相机路径"""
        total_points = len(positions)
        ·

        for i, pos in enumerate(tqdm(positions)):
            if use_file_orientation:
                euler_angles = orientations[i]
                if use_adaptive_pitch:
                    euler_angles = self.adjust_orientation_with_adaptive_pitch(pos, euler_angles)
            else:
                euler_angles = self.generate_progressive_orientation(i, total_points, rotation_type)

            self.set_camera_pose_from_euler(pos, euler_angles)

            wait_time = 3 * delay if self.img_cnt == 0 else delay
            time.sleep(wait_time)

            self.collect_data_at_position()

    def process_all_paths(self, paths_folder: str = "paths", delay: float = 0.1, 
                         use_file_orientation: bool = True, rotation_type: str = "spiral",
                         bounds_file: str = "bounds.json"):
        """处理paths文件夹下的所有JSON文件"""
        
        use_adaptive_pitch = use_file_orientation and self.load_bounds(bounds_file)
        
        json_files = [f for f in sorted(glob.glob(os.path.join(paths_folder, "*.json"))) 
                      if "paths_summary.json" not in f]

        for json_file in json_files:
            path_name = Path(json_file).stem.replace("_", "")
            
            self.create_folders_for_path(path_name)
            self.img_cnt = 0

            positions, orientations = self.load_camera_positions_and_orientations(json_file)
            
            if use_file_orientation:
                self.execute_camera_path(positions, orientations, delay, 
                                       use_adaptive_pitch=use_adaptive_pitch)
            else:
                self.execute_camera_path(positions, None, delay, rotation_type)


def main():
    env_name = "OldLibrary"
    controller = AirSimCameraController(env_name, "front_left")

    if not controller.connect_to_airsim():
        print("无法连接到AirSim")
        return

    controller.process_all_paths(
        paths_folder="paths",
        delay=0.1,
        use_file_orientation=False,
        rotation_type="spiral",
        bounds_file="bounds.json"
    )


if __name__ == "__main__":
    main()