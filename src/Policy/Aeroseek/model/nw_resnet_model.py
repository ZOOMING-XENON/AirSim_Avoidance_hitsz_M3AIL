import time
import torch
import torch.nn as nn
import numpy as np
from torch.autograd import Function
from safetensors.torch import load_file
from typing import Any, Dict, List, Type
import torch.nn.functional as F

import Aeroseek.model.utils.nw_utils as utils
from Aeroseek.model.resnet_backbone import resnet18


class ResNet18(torch.nn.Module):
    def __init__(self, output_dim: int):
        super(ResNet18, self).__init__()
        self.cnn = resnet18(pretrained=False)
        self.cnn.conv1 = torch.nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.cnn.avgpool = torch.nn.Sequential()
        self.cnn.fc = torch.nn.Conv2d(
            512, output_dim, kernel_size=1, stride=1, padding=0, bias=False
        )
        self.features_dim = output_dim
        # output: fc: torch.Size([1, output_dim, 3, 5])

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        return self.cnn(depth)


class Aeroseek(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.in_state_dim = 9
        self.out_img_dim = 64
        self.out_state_dim = 64
        self.header_output_dim = 32
        self.resnet = ResNet18(self.out_img_dim)

        self.traj_num = self.args.traj_num
        self.output_state_dim = 9 * self.args.waypoints_num
        self.output_dim = self.output_state_dim + 6 + 1 + 1  # pva, pv, time, score

        self.state_fc = nn.Linear(self.in_state_dim, self.out_state_dim)
        self.header = self.create_header(
            self.resnet.features_dim + self.out_state_dim,
            self.header_output_dim * self.traj_num,
            net_arch=[256, 256],
        )

        self.plan_mlp = nn.Sequential(
            *[
                nn.Linear(480, 256),
                nn.ReLU(),
                nn.Linear(256, 128),
                nn.ReLU(),
                nn.Linear(128, self.output_dim),
            ]
        )
        self.device = "cuda"
        self.model_type = "resnet18"

    def create_header(
        self,
        input_dim: int,
        output_dim: int,
        net_arch: List[int],
        activation_fn=nn.ReLU,
    ) -> nn.Sequential:

        if len(net_arch) > 0:
            modules = [
                nn.Conv2d(
                    in_channels=input_dim,
                    out_channels=net_arch[0],
                    kernel_size=1,
                    stride=1,
                    padding=0,
                ),
                activation_fn(),
            ]
        else:
            modules = []

        for idx in range(len(net_arch) - 1):
            modules.append(
                nn.Conv2d(
                    in_channels=net_arch[idx],
                    out_channels=net_arch[idx + 1],
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )
            modules.append(activation_fn())

        if output_dim > 0:
            last_layer_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
            modules.append(
                nn.Conv2d(
                    in_channels=last_layer_dim,
                    out_channels=output_dim,
                    kernel_size=1,
                    stride=1,
                    padding=0,
                )
            )
            modules.append(activation_fn())
        return nn.Sequential(*modules)

    def forward(self, depth: torch.Tensor, obs: torch.Tensor, **kwargs):
        # depth: [B, 1, 96, 160]
        # obs: [B, 9]
        B = depth.shape[0]
        depth_feature = self.resnet(depth)  # [B, 64, 3, 5]
        obs_feature = self.state_fc(obs)
        obs_feature = obs_feature[:, :, None, None].expand(
            -1, -1, depth_feature.shape[2], depth_feature.shape[3]
        )  # [B, 64, 3, 5]

        inputs_feature = torch.cat(
            (obs_feature, depth_feature), dim=1
        )  # [B, 128, 3, 5]
        output = self.header(inputs_feature)
        output = output.view(
            B, 
            self.traj_num, 
            self.header_output_dim, 
            output.shape[2], 
            output.shape[3]
        ).view(B, self.traj_num, -1)  # [B, traj_num, 32 * 3 * 5]

        output = self.plan_mlp(output)
        pred_state = torch.nn.functional.tanh(
            output[:, :, :-1]
        )  # state [p p v v a t] 16
        pred_score = torch.nn.functional.relu(output[:, :, -1:])  # score [s] 1
        return torch.cat((pred_state, pred_score), dim=-1)  # [B, traj_num, 16 + 1]

    @staticmethod
    def pred_to_endstate(outputs: torch.Tensor, uav_param: utils.UAVParam):
        # outputs: [B, traj_num, 15 + 1 + 1]
        # [p, p, v, v, a, t, s]
        B, traj_num, _ = outputs.shape
        device, dtype = outputs.device, outputs.dtype

        # outputs = outputs.reshape(-1, 3, 3)
        # ave_length = uav_param.radio_range * 2.0 / uav_param.waypoints_num
        # target_length = torch.zeros(uav_param.waypoints_num, dtype=dtype, device=device).fill_(ave_length)
        # target_length = target_length.cumsum(-1).repeat(outputs.shape[0], 1)

        half_hfov = torch.deg2rad(
            torch.tensor(uav_param.hfov * 0.5, device=device, dtype=dtype)
        )
        half_vfov = torch.deg2rad(
            torch.tensor(uav_param.vfov * 0.5, device=device, dtype=dtype)
        )
        length_dis = torch.tensor(uav_param.length_dis, dtype=dtype, device=device)

        wps_offset = outputs
        delta_yaw = wps_offset[:, :, [0, 3]] * half_hfov  # [B, traj_num, 2]
        delta_pitch = wps_offset[:, :, [1, 4]] * half_vfov  # [B, traj_num, 2]
        length = wps_offset[:, :, [2, 5]] * length_dis + length_dis  # [B, traj_num, 2]

        endstate_x = (
            torch.cos(delta_pitch) * torch.cos(delta_yaw) * length
        )  # [B, traj_num, 2]
        endstate_y = (
            torch.cos(delta_pitch) * torch.sin(delta_yaw) * length
        )  # [B, traj_num, 2]
        endstate_z = torch.sin(delta_pitch) * length  # [B, traj_num, 2]
        endstate_p = torch.stack(
            (endstate_x, endstate_y, endstate_z), dim=-1
        )  # [B, traj_num, 2, 3]

        endstate_v = (
            wps_offset[:, :, [6, 7, 8, 9, 10, 11]] * uav_param.vel_max
        )  # [B, traj_num, 6]
        endstate_v = endstate_v.reshape(
            -1, uav_param.traj_num, 2, 3
        )  # [B, traj_num, 2, 3]

        endstate_a = (
            wps_offset[:, :, [12, 13, 14]] * uav_param.acc_max
        )  # [B, traj_num, 3]
        endstate_a = endstate_a.reshape(
            -1, uav_param.traj_num, 1, 3
        )  # [B, traj_num, 1, 3]

        total_time = torch.tensor(
            [[uav_param.segment_time]], dtype=dtype, device=device
        ).expand(B, traj_num)
        mid_time = outputs[:, :, -2] * total_time / 2 + total_time / 2  # [B, traj_num]
        time_segment = torch.stack((mid_time, total_time), dim=-1)  # [B, traj_num, 2]

        score = outputs[:, :, -1]  # [B, traj_num]
        # print(length[0])
        # endstate_p: [B, traj_num, 2, 3]
        # endstate_v: [B, traj_num, 2, 3]
        # endstate_a: [B, traj_num, 1, 3]
        # time_segment: [B, traj_num, 2]
        # score: [B, traj_num]
        # length: [B, traj_num, 2]
        return endstate_p, endstate_v, endstate_a, time_segment, score, length

    def test_policy(self, depth, vel_c, acc_c, goal_c_dir, uav_param: utils.UAVParam):
        # expand to the batchsize
        depth = np.expand_dims(depth, axis=0)
        vel_c = np.expand_dims(vel_c, axis=0)
        acc_c = np.expand_dims(acc_c, axis=0)
        goal_c_dir = np.expand_dims(goal_c_dir, axis=0)
        # transform observation to body frame
        depth = torch.from_numpy(depth).to(self.device)
        vel_acc_norm_c = uav_param.normalize_obs(np.hstack((vel_c, acc_c)))
        obs_norm_c = np.hstack((vel_acc_norm_c, goal_c_dir))
        obs_norm_input = torch.from_numpy(obs_norm_c).to(self.device).to(torch.float32)
        outputs = self.forward(
            depth=depth, obs=obs_norm_input
        )  # state [p p v v a t score] 16
        endstate_p, endstate_v, endstate_a, time_segment, score, length = (
            self.pred_to_endstate(outputs, uav_param)
        )
        best_traj_id = np.argmin(score.flatten().cpu().numpy())
        return (
            endstate_p.reshape(-1, 2, 3).cpu().numpy(),  # [traj_num, 2, 3]
            endstate_v.reshape(-1, 2, 3).cpu().numpy(),  # [traj_num, 2, 3]
            endstate_a.reshape(-1, 1, 3).cpu().numpy(),  # [traj_num, 1, 3]
            time_segment.reshape(-1, 2).cpu().numpy(),  # [traj_num, 2]
            best_traj_id,
        )


def load_model(args):
    model = Aeroseek(args=args).to(args.device)
    # Load pretrained weights if specified
    if args.ckpt_path:
        print(f"Loading weights from {args.ckpt_path}")
        try:
            ckpt = load_file(args.ckpt_path)
            model.load_state_dict(ckpt, strict=True)
            print("Weights loaded successfully")
        except Exception as e:
            print(f"Error loading weights: {e}")
            print("Continuing with random initialization")
    return model


if __name__ == "__main__":
    all_args = utils.load_config_with_ruamel(
        "src/Policy/Aeroseek/config/nw_config.yaml"
    )
    uav_param = utils.UAVParam(all_args)
    model = Aeroseek(all_args)
    x = torch.randn(2, 1, 96, 160)
    obs = torch.randn(2, 9)
    outputs = model(x, obs)
    # outputs = torch.rand(2, 1, 17)
    # outputs[1, 0, -2] = torch.tensor([1])
    endstate_p, endstate_v, endstate_a, time_segment, score, length = (
        model.pred_to_endstate(outputs, uav_param)
    )
    # print(outputs.shape)
    print(
        endstate_p.shape, endstate_v.shape, endstate_a.shape, score.shape, length.shape
    )
    print(time_segment.shape, sep="\n")
