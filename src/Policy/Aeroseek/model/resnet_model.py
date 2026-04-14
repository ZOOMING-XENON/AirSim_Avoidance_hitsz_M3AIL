import time
import torch
import torch.nn as nn
import numpy as np
from torch.autograd import Function
from safetensors.torch import load_file
from typing import Any, Dict, List, Type

import Aeroseek.model.utils.utils as utils
from Aeroseek.model.resnet_backbone import resnet18


class ResNet18(torch.nn.Module):
    def __init__(self, output_dim: int, primitive_shape: int):
        super(ResNet18, self).__init__()
        self.cnn = resnet18(pretrained=False)
        self.cnn.conv1 = torch.nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if (primitive_shape != 1):
            self.cnn.avgpool = torch.nn.Sequential()
        self.cnn.fc = torch.nn.Conv2d(512, output_dim, kernel_size=1, stride=1, padding=0, bias=False)
        self.features_dim = output_dim
        # output: fc: torch.Size([1, 64, 5, 3])

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        return self.cnn(depth)
    
class Aeroseek(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.resnet = ResNet18(64, 1)
        self.header = self.create_header(64 + 9, 10 * self.args.traj_num, net_arch=[256, 256])
        self.device = "cuda"
        self.model_type = "resnet18"

    def create_header(self,
                      input_dim: int, # hidden state + vel + acc + goal
                      output_dim: int, # (action dim + score) * h * w
                      net_arch: List[int],
                      activation_fn = nn.ReLU,
                      squash_output: bool = False,
                      ) -> nn.Sequential:

        if len(net_arch) > 0:
            modules = [nn.Conv2d(in_channels=input_dim, out_channels=net_arch[0], kernel_size=1, stride=1, padding=0), activation_fn()]
        else:
            modules = []

        for idx in range(len(net_arch) - 1):
            modules.append(nn.Conv2d(in_channels=net_arch[idx], out_channels=net_arch[idx + 1], kernel_size=1, stride=1, padding=0))
            modules.append(activation_fn())

        if output_dim > 0:
            last_layer_dim = net_arch[-1] if len(net_arch) > 0 else input_dim
            modules.append(nn.Conv2d(in_channels=last_layer_dim, out_channels=output_dim, kernel_size=1, stride=1, padding=0))

        if squash_output:
            modules.append(nn.Tanh())
        return nn.Sequential(*modules)
    
    def forward(self, depth: torch.Tensor, obs: torch.Tensor, **kwargs):
        obs_feature = obs.unsqueeze(-1).unsqueeze(-1)
        depth_feature = self.resnet(depth)
        inputs_feature = torch.cat((obs_feature, depth_feature), dim=1)
        output = self.header(inputs_feature).flatten(1).reshape(-1, 10)
        pred_state = torch.nn.functional.tanh(output[:, :9])
        pred_loss = torch.nn.functional.relu(output[:, 9:10])
        return torch.cat((pred_state, pred_loss), dim=-1)  # [B * traj_num, state_dim]

    @staticmethod
    def pred_to_endstate(outputs: torch.Tensor, uav_param: utils.UAVParam):
        ave_length = uav_param.radio_range * 2.0 / uav_param.traj_num
        device, dtype = outputs.device, outputs.dtype

        half_hfov = torch.deg2rad(torch.tensor(uav_param.hfov * 0.5, device=device, dtype=dtype))
        half_vfov = torch.deg2rad(torch.tensor(uav_param.vfov * 0.5, device=device, dtype=dtype))

        delta_yaw   = outputs[:, 0] * half_hfov
        delta_pitch = outputs[:, 1] * half_vfov
        length      = outputs[:, 2] * uav_param.radio_range + uav_param.radio_range  # [N]

        endstate_x = torch.cos(delta_pitch) * torch.cos(delta_yaw) * length
        endstate_y = torch.cos(delta_pitch) * torch.sin(delta_yaw) * length
        endstate_z = torch.sin(delta_pitch) * length
        endstate_p = torch.stack((endstate_x, endstate_y, endstate_z), dim=1)  # [N,3]

        endstate_vp = outputs[:, 3:6] * uav_param.vel_max
        endstate_ap = outputs[:, 6:9] * uav_param.acc_max
        loss_pred   = outputs[:, 9:10]                   # [N,1]
        endstate    = torch.cat((endstate_p, endstate_vp, endstate_ap, loss_pred), dim=-1)  # [N,10]

        target_length = torch.full((endstate_p.size(0), 1), ave_length, device=device, dtype=dtype)  # [N,1]

        T = uav_param.traj_num
        start_state = torch.zeros_like(endstate_p)             # [N,3]
        start_state = start_state.view(-1, T, 3)
        start_state[:, 1:, :] = endstate_p.view(-1, T, 3)[:, :-1, :]
        start_state = start_state.view(-1, 3)                  # [N,3]

        length_cost = (torch.linalg.norm(endstate_p - start_state, dim=-1, keepdim=True) - target_length).pow(2)  # [N,1]
        return endstate, length, length_cost

    
    def test_policy(
        self, depth, vel_c, acc_c, goal_c_dir, uav_param: utils.UAVParam
    ):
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
        outputs = self.forward(depth=depth, obs=obs_norm_input)
        return self.pred_to_endstate(outputs, uav_param)[0][:, :9].cpu().numpy().reshape(-1, uav_param.traj_num, 9)
    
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
    model = Aeroseek()
    x = torch.randn(1, 1, 480, 640)
    obs = torch.randn(1,9)
    y = model(x, obs)
    print(y.shape)