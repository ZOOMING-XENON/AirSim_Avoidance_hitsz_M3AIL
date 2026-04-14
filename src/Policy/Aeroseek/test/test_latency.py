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

def main():
    # Initialize model optimizer param
    all_args = utils.load_config("results/20250913_203857/all_args.json")
    all_args.ckpt_path = "results/20250913_203857/checkpoint-60420/model.safetensors"
    all_args.ctrl_dt = 0.02
    all_args.traj_topic = "/traj_data"
    all_args.cmd_topic = "/position_cmd"
    all_args.arrived_topic = "/airsim_node/drone_1/arrived"
    all_args.odom_topic = "/airsim_node/drone_1/odom_local_ros"
    all_args.depth_topic = "/airsim_node/drone_1/front_center/DepthPlanner"
    # Load model
    model = load_model(all_args)
    model.eval()
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    # Initialize Net
    test_cnt = 150
    with torch.no_grad():
        start_time = time.time()
        for i in range(test_cnt):
            depth = torch.randn(1, 1, all_args.img_height, all_args.img_width).to(all_args.device)
            obs_s = torch.randn(1, 9).to(all_args.device)
            _ = model(depth, obs_s)
        end_time = time.time()
        print(f"Average inference time: {(end_time - start_time) / test_cnt:.6f}s")

if __name__ == "__main__":
    main()