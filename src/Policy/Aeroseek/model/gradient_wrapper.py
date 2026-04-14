import sys
import torch
import numpy as np
import traj_opt_bridge
import torch.nn.functional as F
from scipy.spatial.transform import Rotation as R


class Env_Grad:
    def __init__(self, batch_size):
        self.bridge = traj_opt_bridge.TrajOptimizationBridge()
        self.env_grad_ = np.zeros(
            [batch_size, 3 * 6 + 1], dtype=np.float32
        )  # grad of current pred [traj_coeff(18), traj_time(1)]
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
        self.bridge.getCostAndGradientBatch_v1(
            traj_coeff,
            traj_time,
            map_id,
            self.env_grad_,
            self.env_cost_,
        )
        return (
            self.env_cost_.copy(),
            self.env_grad_.copy(),
        )


class CollisionCostLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, traj_coeff, traj_time, map_id, env_grad: Env_Grad):
        #
        cost, grad = env_grad.getCostAndGradientBatch(traj_coeff, traj_time, map_id)
        # print(np.max(grad), np.min(grad), np.mean(grad))
        # print(grad.shape)
        # grad = np.minimum(grad, 1.0)  # Gradient clipping: Prevent excessively large values.
        cost = torch.tensor(cost).to(traj_coeff)
        grad = torch.tensor(grad).to(traj_coeff) # [batch_size, 3 * 6 + 1]
        ctx.save_for_backward(grad)
        cost.requires_grad = True
        return cost # [batch_size, 1]

    @staticmethod
    def backward(ctx, cost_grad_input):
        # print("cost_grad_input.shape",cost_grad_input.shape)
        (grad,) = ctx.saved_tensors # [batch_size, 3 * 6 + 1]
        # print("grad.shape",grad.shape)
        traj_coeff_grad = torch.bmm(
            grad[:, :-1].unsqueeze(-1), cost_grad_input.unsqueeze(-1)
        ).squeeze(dim=-1)
        traj_time_grad = torch.bmm(
            grad[:, -1:].unsqueeze(-1), cost_grad_input.unsqueeze(-1)
        ).squeeze()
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
