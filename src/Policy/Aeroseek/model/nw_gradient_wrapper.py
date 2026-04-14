import sys
import torch
import numpy as np
import traj_opt_bridge
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R


class Env_Grad:
    def __init__(self, batch_size, poly_order, waypoints_num):
        self.batch_size = batch_size
        self.poly_order = poly_order
        self.waypoints_num = waypoints_num
        self.bridge = traj_opt_bridge.TrajOptimizationBridge()
        self.env_grad_ = np.zeros(
            [batch_size, 3 * (poly_order + 1) * waypoints_num + waypoints_num], dtype=np.float32
        )  # grad of current pred [traj_coeff, traj_time]
        self.env_cost_ = np.zeros(
            [batch_size, 1], dtype=np.float32
        )  # cost of current pred

    def tensor_to_numpy(self, tensor: torch.Tensor):
        if isinstance(tensor, torch.Tensor):
            return tensor.detach().cpu().numpy()
        return tensor

    def getCostAndGradientBatch(self, traj_coeff, traj_time, map_id):
        traj_coeff = self.tensor_to_numpy(traj_coeff)
        traj_time = self.tensor_to_numpy(traj_time)
        map_id = self.tensor_to_numpy(map_id)
        self.bridge.getCostAndGradientBatch_v2(
            traj_coeff,
            traj_time,
            map_id,
            self.env_grad_,
            self.env_cost_,
        )
        # print(self.env_grad_, self.env_cost_, sep="\n")
        return (
            self.env_cost_.copy(),
            self.env_grad_.copy(),
            self.poly_order,
            self.waypoints_num,
        )


class CollisionCostLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, traj_coeff, traj_time, map_id, env_grad: Env_Grad):
        # traj_coeff: [batch_size, waypoints_num * xyz * (P+1)]
        # traj_time: [batch_size, waypoints_num]
        cost, grad, poly_order, waypoints_num = env_grad.getCostAndGradientBatch(
            traj_coeff, traj_time, map_id
        )
        # print(np.max(grad), np.min(grad), np.mean(grad))
        # print(grad.shape)
        # grad = np.minimum(grad, 1.0)  # Gradient clipping: Prevent excessively large values.
        cost = torch.tensor(cost).to(traj_coeff)
        grad = torch.tensor(grad).to(
            traj_coeff
        )  # [batch_size, 3 * (poly_order + 1) * waypoints_num]
        ctx.poly_order = poly_order
        ctx.waypoints_num = waypoints_num
        ctx.save_for_backward(grad)
        cost.requires_grad = True
        return cost  # [batch_size, 1]

    @staticmethod
    def backward(ctx, cost_grad_input):
        # print("cost_grad_input.shape",cost_grad_input.shape)
        (grad,) = (
            ctx.saved_tensors
        )  # [batch_size, 3 * (poly_order + 1) * waypoints_num + waypoints_num]
        # print("grad.shape",grad.shape)
        traj_coeff_grad = torch.bmm(
            grad[:, : 3 * (ctx.poly_order + 1) * ctx.waypoints_num].unsqueeze(-1), cost_grad_input.unsqueeze(-1)
        ).squeeze(dim=-1)
        traj_time_grad = torch.bmm(
            grad[:, -ctx.waypoints_num:].unsqueeze(-1), cost_grad_input.unsqueeze(-1)
        ).squeeze()
        # print(traj_coeff_grad.shape)
        return traj_coeff_grad, None, None, None


if __name__ == "__main__":
    # from Aeroseek.model.utils.utils import load_config_with_ruamel

    # config = load_config_with_ruamel("src/Policy/Aeroseek/config/config.yaml")
    # traj_opt = TrajOptBridge(config.num_batchs)

    # states = np.random.randn(config.num_batchs, 13)  # pos_w vel_b acc_b quat_wb
    # states[:, 9:] = np.array([[1, 0, 0, 0]], dtype=np.float32)  # wxyz

    # goals = np.random.randn(config.num_batchs, 3)  # goal_w

    # traj_ids = np.zeros((config.num_batchs, 1), dtype=np.float32)

    # end_states = np.random.randn(config.num_batchs, 9) # x_pva y_pva z_pva (body frame)
    # # print(state.shape, goal.shape, traj_id.shape, end_states.shape)

    # traj_opt.setStates(states)
    # traj_opt.setGoals(goals)
    # cost, grad, cost_component = traj_opt.getCostAndGradientBatch(end_states, traj_ids)
    # print(cost.shape, grad.shape, cost_component.shape)
    pass
