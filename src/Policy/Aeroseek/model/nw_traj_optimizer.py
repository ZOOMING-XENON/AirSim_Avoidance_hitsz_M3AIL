import time
import numpy as np
import torch
import torch.nn.functional as F

import Aeroseek.model.utils.nw_utils as utils
from Aeroseek.model import nw_gradient_wrapper
from Aeroseek.model.dataset import Aeroseek_Dataset
from Aeroseek.model.nw_traj_generator import (
    TrajectoryEvaluator,
    TrajGenerator,
    Poly7Traj,
)


# ----------- TrajOptimizer -------------
class TrajOptimizer:
    def __init__(self, config=None):
        self.config = config
        self.traj_num = config.traj_num
        self.poly_order = config.poly_order
        self.waypoints_num = config.waypoints_num
        self.batch_size = config.num_batches * config.traj_num
        self.cost_goal_weight = config.wg
        self.cost_smooth_weight = config.ws
        self.cost_collide_weight = config.wc
        self.traj_generator = TrajGenerator(self.config)
        self.env_grad_layer = nw_gradient_wrapper.CollisionCostLayer.apply
        self.env_grad_wrapper = nw_gradient_wrapper.Env_Grad(
            self.batch_size, self.poly_order, self.waypoints_num
        )

    def optimize_trajectory(
        self,
        start_state: torch.Tensor,
        mid_state: torch.Tensor,
        end_state: torch.Tensor,
        Time,  # [batch_size, 2] -> [mid_time, total_time]
        map_id,  # [batch_size]
        target_velocity,  # None
        target_position,  # [batch_size, 3]
    ):
        # start_state: [[xp yp zp xv yv zv xa ya za]] in world frame [batch_size, 9]
        # mid_state:   [[xp yp zp xv yv zv]] in world frame [batch_size, 6]
        # end_state:   [[xp yp zp xv yv zv xa ya za]] in world frame [batch_size, 9]
        # print(start_state)
        # print(mid_state)
        # print(end_state)
        # print(Time)
        # print(map_id)
        # print(target_position)
        self.traj_generator.QPGeneration(Time[:, 0], Time[:, 1])
        dfx = start_state[:, [0, 3, 6]].reshape(-1, 3)
        dfy = start_state[:, [1, 4, 7]].reshape(-1, 3)
        dfz = start_state[:, [2, 5, 8]].reshape(-1, 3)

        dmx = mid_state[:, [0, 3]].reshape(-1, 2)
        dmy = mid_state[:, [1, 4]].reshape(-1, 2)
        dmz = mid_state[:, [2, 5]].reshape(-1, 2)

        dpx = end_state[:, [0, 3, 6]].reshape(-1, 3)
        dpy = end_state[:, [1, 4, 7]].reshape(-1, 3)
        dpz = end_state[:, [2, 5, 8]].reshape(-1, 3)

        dx = torch.cat((dfx, dmx, dpx), dim=-1)  # [B, 8]
        dy = torch.cat((dfy, dmy, dpy), dim=-1)  # [B, 8]
        dz = torch.cat((dfz, dmz, dpz), dim=-1)  # [B, 8]

        coeff = self.get_coefficients(dx, dy, dz)  # [batch_size, 3 * 8]
        poly7_traj = Poly7Traj(coeff)
        # return poly7_traj
        # Calculate the cost
        time_batch = Time[:, 1:]  # [batch_size, 1]
        cost_smooth = self.get_smooth_cost(dx, dy, dz)  # [batch_size, 1]
        cost_collide = self.get_collision_cost(coeff, time_batch, map_id)
        cost_goal = self.get_goal_cost(end_state[:, :3], target_position)
        total_cost = (
            self.cost_goal_weight * cost_goal
            + self.cost_collide_weight * cost_collide
            + self.cost_smooth_weight * cost_smooth
        )
        cost_components = {
            "cost_goal": cost_goal.detach().mean().item(),
            "cost_smooth": cost_smooth.detach().mean().item(),
            "cost_collide": cost_collide.detach().mean().item(),
            "total_cost": total_cost,  # [batch_size, 1]
        }
        # print(cost_components)
        return cost_components, poly7_traj

    def get_smooth_cost(self, dx, dy, dz):
        dx = dx.unsqueeze(-2)  # [batch_size, 1, 8]
        dy = dy.unsqueeze(-2)  # [batch_size, 1, 8]
        dz = dz.unsqueeze(-2)  # [batch_size, 1, 8]
        R_ = self.traj_generator.getR()  # [batch_size, 8, 8]
        cost_smooth = (
            dx @ R_ @ dx.transpose(-2, -1)
            + dy @ R_ @ dy.transpose(-2, -1)
            + dz @ R_ @ dz.transpose(-2, -1)
        )
        return cost_smooth.squeeze(-1)  # [batch_size, 1]

    def get_goal_cost(self, end_state: torch.Tensor, goal_w: torch.Tensor):
        # end_state: [batch_size, 3]
        # goal_w: [batch_size, 3]
        cost_goal_f = torch.sum((end_state - goal_w) ** 2, dim=-1, keepdim=True)
        return cost_goal_f  # [batch_size, 1]

    def get_collision_cost(
        self, coeff: torch.Tensor, time: torch.Tensor, map_id: torch.Tensor
    ):
        # coeff: [batch_size, 3*8]
        # time: [batch_size, 1]
        B, D = coeff.shape
        # print(coeff.dtype)
        cost_collide = self.env_grad_layer(coeff, time, map_id, self.env_grad_wrapper)
        return cost_collide  # [batch_size, 1]

    def get_coefficients(self, dx, dy, dz):
        # dx: [batch_size, 8]
        # dy: [batch_size, 8]
        # dz: [batch_size, 8] world frame
        dx = dx.unsqueeze(-2)  # [batch_size, 1, 8]
        dy = dy.unsqueeze(-2)  # [batch_size, 1, 8]
        dz = dz.unsqueeze(-2)  # [batch_size, 1, 8]
        L_ = self.traj_generator.getL()  # [batch_size, 8, 8]
        coeff_x = (L_ @ dx.transpose(-2, -1)).transpose(-2, -1)  # [batch_size, 1, 8]
        coeff_y = (L_ @ dy.transpose(-2, -1)).transpose(-2, -1)  # [batch_size, 1, 8]
        coeff_z = (L_ @ dz.transpose(-2, -1)).transpose(-2, -1)  # [batch_size, 1, 8]
        coeff = torch.cat((coeff_x, coeff_y, coeff_z), dim=-1)  # [batch_size, 1, 3*8]
        return coeff.squeeze(-2)  # [batch_size, 3*8]


def visualize_trajectory(traj: Poly7Traj, total_time: float, start, mid, end):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    t_plot = torch.linspace(0, total_time, 200)  # 生成200个点以绘制平滑曲线
    positions = traj.get_position(t_plot)

    pos_np = positions.cpu().numpy()
    start_pos = start[0, 0:3].cpu().numpy()
    mid_pos = mid[0, 0:3].cpu().numpy()
    end_pos = end[0, 0:3].cpu().numpy()

    ax.plot(
        pos_np[:, 0],
        pos_np[:, 1],
        pos_np[:, 2],
        label="Generated Trajectory",
        color="b",
    )

    ax.scatter(
        start_pos[0],
        start_pos[1],
        start_pos[2],
        c="green",
        s=100,
        marker="o",
        label="Start Point",
    )
    ax.scatter(
        mid_pos[0],
        mid_pos[1],
        mid_pos[2],
        c="orange",
        s=100,
        marker="s",
        label="Mid Point",
    )
    ax.scatter(
        end_pos[0],
        end_pos[1],
        end_pos[2],
        c="red",
        s=100,
        marker="^",
        label="End Point",
    )

    ax.set_title("3D Trajectory Visualization")
    ax.set_xlabel("X axis")
    ax.set_ylabel("Y axis")
    ax.set_zlabel("Z axis")
    ax.legend()
    ax.grid(True)

    # ax.set_aspect('equal', 'box')

    plt.show()


# =========================
# Demo (batched)
# =========================

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from Aeroseek.model.nw_resnet_model import Aeroseek

    # torch.set_default_dtype(torch.float64)
    all_args = utils.load_config_with_ruamel(
        "src/Policy/Aeroseek/config/nw_config.yaml"
    )
    traj_opti = TrajOptimizer(all_args)
    test_start_state = torch.tensor(
        [[29.1091, 38.7382,  1.3600,  2.1067, -3.1184,  2.1025, -0.4482,  1.7958,
         -0.9396]],  # pos  # vel  # acc
        dtype=torch.float32,
    )
    print(f"start_state:\n{test_start_state}")

    test_mid_state = torch.tensor(
        [[30.9707, 36.9389,  2.0344, -0.2732, -0.3387,  0.0996]], dtype=torch.float32  # pos  # vel
    )
    print(f"mid_state:\n{test_mid_state}")

    test_end_state = torch.tensor(
        [[33.9610, 34.6570,  2.9538, -0.1664,  0.4383, -0.3477, -0.0530, -0.0428,
         -0.3048]],  # pos  # vel  # acc
        dtype=torch.float32,
    )
    print(f"end_state:\n{test_end_state}")

    T = torch.tensor([[0.9675, 2.0000]])
    map_id = torch.tensor([0], dtype=torch.int32)
    target_position = torch.tensor([[10.0, 0.0, 1.0]], dtype=torch.float32)
    poly7_traj = traj_opti.optimize_trajectory(
        test_start_state,
        test_mid_state,
        test_end_state,
        T,
        map_id,
        None,
        target_position,
    )
    # print(cost_components)
    visualize_trajectory(poly7_traj, T[0, 1], test_start_state, test_mid_state, test_end_state)
    # print(f"smooth cost: {cost_smooth}")
    # uav_param = utils.UAVParam(all_args)
    # model = Aeroseek(all_args)
    # dataset = Aeroseek_Dataset(all_args)
    # x = torch.randn(2, 1, 96, 160)
    # obs = torch.randn(2, 9)
    # y = model(x, obs)
    # endstate_p, length = model.pred_to_endstate(y, uav_param)
    # startstate_p = torch.zeros_like(endstate_p[:, :1, :])
    # endstate_p = torch.cat((startstate_p, endstate_p), dim=1)
