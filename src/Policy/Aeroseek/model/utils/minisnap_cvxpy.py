import time
import diffcp
import numpy as np
import torch
import torch.nn.functional as F
import cvxpy as cp
from cvxpylayers.torch import CvxpyLayer

import Aeroseek.model.utils.nw_utils as utils
from Aeroseek.model import nw_gradient_wrapper
from Aeroseek.model.dataset import Aeroseek_Dataset
from Aeroseek.model.nw_traj_generator import TrajectoryEvaluator

# =========================
#  Percent -> durations
# =========================


def time_from_percent_softmax(logits: torch.Tensor, T_total: torch.Tensor):
    p = F.softmax(logits, dim=-1)
    T_seg = p * T_total.unsqueeze(-1)
    return T_seg, p


def time_from_percent_softmax_min(
    logits: torch.Tensor, T_total: torch.Tensor, T_min: float = 0.05
):
    M = logits.size(-1)
    remain = T_total - M * T_min
    remain = torch.clamp(remain, min=1e-8)
    p = F.softmax(logits, dim=-1)
    T_seg = T_min + remain.unsqueeze(-1) * p
    return T_seg, p


def time_from_percent_softplus(
    u: torch.Tensor, T_total: torch.Tensor, eps: float = 1e-3
):
    a = F.softplus(u) + eps
    p = a / a.sum(dim=-1, keepdim=True)
    T_seg = p * T_total.unsqueeze(-1)
    return T_seg, p


# =========================
#  Polynomial basis & Q
# =========================


def poly_basis_row(order: int, tau: torch.Tensor, T: torch.Tensor, P: int = 7):
    # tau: [B]
    # T: [B]
    k = torch.arange(P + 1, dtype=tau.dtype, device=tau.device)
    coeff = torch.ones_like(k)
    for r in range(order):
        coeff = coeff * torch.clamp(k - r, min=0)
    p = torch.clamp(k - order, min=0)  # [P+1]
    tau = tau.unsqueeze(-1)  # [B, 1]
    basis = coeff.unsqueeze(0) * (tau ** p.unsqueeze(0))  # [B, P+1]
    if order > 0:
        basis = basis / (T.unsqueeze(-1) ** order)
    return basis  # [B, P+1]


def Q_block(T: torch.Tensor, P: int = 7, nth: int = 4):
    # T: [B * M]
    k = torch.arange(P + 1, device=T.device, dtype=torch.long)
    fac = torch.ones_like(k, dtype=T.dtype)
    for r in range(nth):
        fac = fac * torch.clamp(k - r, min=0).to(T.dtype)
    i = k.view(-1, 1)
    j = k.view(1, -1)
    mask = (i >= nth) & (j >= nth)
    base = torch.zeros((P + 1, P + 1), dtype=T.dtype, device=T.device)
    base = torch.where(
        mask,
        (fac[i] * fac[j]) / (i.to(T.dtype) + j.to(T.dtype) - 2 * nth + 1),
        base,
    )
    base = base / (T.unsqueeze(-1).unsqueeze(-1) ** (2 * nth - 1))
    eye = (
        torch.eye(P + 1, device=T.device, dtype=T.dtype)
        .unsqueeze(0)
        .expand(T.shape[0], -1, -1)
    )
    base = 0.5 * (base + base.transpose(-1, -2)) + 1e-9 * eye
    return base


def block_diag(blocks: torch.Tensor) -> torch.Tensor:
    # blocks: (B, M, P + 1, P + 1)
    B, M, n, _ = blocks.shape
    out = blocks.new_zeros(B, M * n, M * n)
    for s in range(M):
        out[:, s * n : (s + 1) * n, s * n : (s + 1) * n] = blocks[:, s]
    return out  # (B, M * n, M * n)


# =========================
# Constraints (1D, batched)
# =========================


def build_Ad_1d(
    waypoints: torch.Tensor, T: torch.Tensor, P=7, C=3, start=None, goal=None
):
    B, Mp1 = waypoints.shape
    M = Mp1 - 1
    nvar = (P + 1) * M
    ncon = 2 + 2 * (M - 1) + C * (M - 1)
    if start is not None and "vel" in start:
        ncon += 1
    if start is not None and "acc" in start:
        ncon += 1
    if goal is not None and "vel" in goal:
        ncon += 1
    if goal is not None and "acc" in goal:
        ncon += 1

    A = T.new_zeros(B, ncon, nvar, dtype=T.dtype)
    d = T.new_zeros(B, ncon, dtype=T.dtype)
    row_idx = 0

    def add(seg, tau_scalar, order, value_vec):
        nonlocal row_idx
        tau = T.new_full((B,), float(tau_scalar))  # [B]
        basis = poly_basis_row(order, tau, T[:, seg], P)  # [B, P+1]
        i0 = seg * (P + 1)
        i1 = (seg + 1) * (P + 1)
        A[:, row_idx, i0:i1] = basis
        d[:, row_idx] = value_vec
        row_idx += 1

    add(0, 0.0, 0, waypoints[:, 0])
    add(M - 1, 1.0, 0, waypoints[:, -1])

    for s in range(M - 1):
        add(s, 1.0, 0, waypoints[:, s + 1])
        add(s + 1, 0.0, 0, waypoints[:, s + 1])

    if start is not None:
        if "vel" in start:
            add(0, 0.0, 1, start["vel"])
        if "acc" in start:
            add(0, 0.0, 2, start["acc"])
    if goal is not None:
        if "vel" in goal:
            add(M - 1, 1.0, 1, goal["vel"])
        if "acc" in goal:
            add(M - 1, 1.0, 2, goal["acc"])

    for s in range(M - 1):
        for r in range(1, C + 1):
            tau1 = T.new_full((B,), 1.0)
            tau0 = T.new_full((B,), 0.0)
            left = poly_basis_row(r, tau1, T[:, s], P)
            right = poly_basis_row(r, tau0, T[:, s + 1], P)
            i0 = s * (P + 1)
            i1 = (s + 1) * (P + 1)
            j0 = (s + 1) * (P + 1)
            j1 = (s + 2) * (P + 1)
            A[:, row_idx, i0:i1] = left
            A[:, row_idx, j0:j1] = -right
            d[:, row_idx] = 0.0
            row_idx += 1
    return A, d


# =========================
# QP layer
# =========================


def build_layer_qp(nvar, ncon):
    b = cp.Variable(nvar)
    Lp = cp.Parameter((nvar, nvar), name="L")
    Ap = cp.Parameter((ncon, nvar), name="A")
    dp = cp.Parameter(ncon, name="d")
    obj = 0.5 * cp.sum_squares(Lp @ b)
    cons = [Ap @ b == dp]
    prob = cp.Problem(cp.Minimize(obj), cons)
    return CvxpyLayer(prob, parameters=[Lp, Ap, dp], variables=[b])


_LAYER_CACHE = {}

# =========================
# Min-Snap 1D (batched)
# =========================


def minsnap_1d_cvx(waypoints, T, P=7, nth=4, C=3, start=None, goal=None):
    # T: [B, M]
    B, Mp1 = waypoints.shape
    M = Mp1 - 1
    blocks = Q_block(T.reshape(B * M), P, nth).reshape(B, M, P + 1, P + 1)
    Q = block_diag(blocks)  # (B, M * (P+1), M * (P+1))
    Q = 0.5 * (Q + Q.transpose(-1, -2)) + 1e-6 * torch.eye(
        Q.shape[-1], dtype=Q.dtype, device=Q.device
    ).unsqueeze(0)
    L = torch.linalg.cholesky(Q)  # (B, M * (P+1), M * (P+1))
    A, d = build_Ad_1d(
        waypoints, T, P, C, start, goal
    )  # A: (B, ncon, nvar) b: (B, ncon)
    nvar, ncon = Q.shape[-1], A.shape[1]
    key = (nvar, ncon)
    if key not in _LAYER_CACHE:
        _LAYER_CACHE[key] = build_layer_qp(nvar, ncon)
    layer = _LAYER_CACHE[key]
    Lp = L.to(torch.float64)
    Ap = A.to(torch.float64)
    dp = d.to(torch.float64)
    # b_star = []
    # for b in range(B):
    #     start_time = time.time()
    #     (sol,) = layer(Lp[b], Ap[b], dp[b])  # [nvar]
    #     end_time = time.time()
    #     print(f"build_layer_qp cost: {end_time - start_time}")
    #     b_star.append(sol)
    # b_star = torch.stack(b_star, dim=0)  # [b, nvar]
    try:
        (sol,) = layer(Lp, Ap, dp)
    except diffcp.cone_program.SolverError:
        return None
    b_star = sol  # [b, nvar]
    return b_star.reshape(B, M, P + 1).to(torch.float32)


# =========================
# Min-Snap 3D (batched)
# =========================

def minsnap_3d_cvx(waypoints_xyz, T, P=7, nth=4, C=3, start=None, goal=None):
    # waypoints_xyz: [B, M+1, 3],  T: [B, M]
    B, Mp1, _ = waypoints_xyz.shape
    M = Mp1 - 1

    wp_1d = waypoints_xyz.permute(2, 0, 1).reshape(3 * B, Mp1)  # [3B, M+1]
    T_rep = T.repeat(3, 1)  # [3B, M]

    def stack_axis_param(dct):
        if dct is None:
            return None
        out = {}
        if "vel" in dct:
            out["vel"] = torch.cat(
                [dct["vel"][:, 0], dct["vel"][:, 1], dct["vel"][:, 2]], dim=0
            )  # [3B]
        if "acc" in dct:
            out["acc"] = torch.cat(
                [dct["acc"][:, 0], dct["acc"][:, 1], dct["acc"][:, 2]], dim=0
            )  # [3B]
        return out

    st = stack_axis_param(start)
    gl = stack_axis_param(goal)
    b = minsnap_1d_cvx(wp_1d, T_rep, P, nth, C, st, gl)  # [3B, M, P+1]
    if b is None:
        return None
    coeffs = b.view(3, B, M, P + 1).permute(1, 2, 3, 0).contiguous()
    return coeffs


def allocate_time_batch(waypoints, max_vel, max_acc):
    """
    Args:
        waypoints (torch.Tensor): [B, N, D]
        max_vel (float)
        max_acc (float)
    """
    waypoints = waypoints.clone().detach()
    delta_dist = torch.linalg.norm(waypoints[:, 1:, :] - waypoints[:, :-1, :], dim=-1)
    t = max_vel / max_acc
    dist_threshold_1 = max_acc * t * t
    times = torch.zeros_like(delta_dist)
    trapezoidal_mask = delta_dist > dist_threshold_1
    times[trapezoidal_mask] = (
        2 * t + (delta_dist[trapezoidal_mask] - dist_threshold_1) / max_vel
    )
    triangular_mask = ~trapezoidal_mask
    times[triangular_mask] = torch.sqrt(delta_dist[triangular_mask] / max_acc)
    return times


# ----------- TrajOptimizer -------------
class TrajOptimizer:
    def __init__(self, config=None):
        self.config = config
        self.traj_num = config.traj_num
        self.poly_order = config.poly_order
        self.waypoints_num = config.waypoints_num
        self.batch_size = config.num_batches * config.traj_num
        self.cost_dir_weight = config.wd
        self.cost_goal_weight = config.wg
        self.cost_length_weight = config.wl
        self.cost_collide_weight = config.wc
        self.env_grad_layer = nw_gradient_wrapper.CollisionCostLayer.apply
        self.env_grad_wrapper = nw_gradient_wrapper.Env_Grad(
            self.batch_size, self.poly_order, self.waypoints_num
        )

    def optimize_trajectory(
        self,
        waypoints: torch.Tensor,
        constraints: torch.Tensor,
        max_vel,
        max_acc,
        map_id,  # [batch_size]
        target_velocity,
        target_position,  # [batch_size, 3]
        endstate_pb,  # [B * traj_num, wps_num, 3]
        obs,  # [B, 9]
        length,  # [B * traj_num, wps_num]
    ):
        # waypoints: [batch_size, 1 + waypoints_num, 3]
        # constraints: [[v[s] a[s], v[e], a[e]]] in world frame [batch_size, 2, 6]
        T_seg = allocate_time_batch(waypoints, max_vel, max_acc)
        start = {
            "vel": constraints[:, 0, :3],  # [B, 3]
            "acc": constraints[:, 0, 3:],  # [B, 3]
        }
        goal = {
            "vel": constraints[:, 1, :3],  # [B, 3]
            "acc": constraints[:, 1, 3:],  # [B, 3]
        }
        coeffs = minsnap_3d_cvx(
            waypoints, T_seg, P=7, nth=4, C=3, start=start, goal=goal
        )  # [batch_size, waypoints_num, P+1, 3] include xyz

        if coeffs is None:
            return None, None
        # Calculate the cost
        cost_dir, cost_len = self.get_smooth_cost(endstate_pb, obs, length)
        cost_collide = self.get_collision_cost(coeffs, T_seg, map_id)
        cost_goal = self.get_goal_cost(waypoints[:, -1, :], target_position)
        total_cost = (
            self.cost_goal_weight * cost_goal
            + self.cost_collide_weight * cost_collide
            + self.cost_dir_weight * cost_dir
            + self.cost_length_weight * cost_len
        )
        cost_components = {
            "cost_dir": cost_dir.detach().clone().mean().item(),
            "cost_len": cost_len.detach().clone().mean().item(),
            "cost_goal": cost_goal.detach().clone().mean().item(),
            "cost_collide": cost_collide.detach().clone().mean().item(),
            "total_cost": total_cost,  # [batch_size, 1]
        }
        return cost_components, coeffs

    def get_smooth_cost(self, endstate_pb, obs, length):
        # endstate_pb: [B * traj_num, wps_num, 3]
        # obs: [B, 9] -> vel_b, acc_b, goal_b_dir
        # length: [B * traj_num, wps_num]
        obs = obs.repeat_interleave(self.config.traj_num, dim=0)
        goal_b = obs[:, 6:9]  # [B * traj_num, 3]
        vel_b_raw = obs[:, 0:3]  # [B * traj_num, 3]

        epsilon = 1e-6

        vel_norm = torch.linalg.norm(vel_b_raw, dim=1, keepdim=True)
        vel_b_norm = vel_b_raw / (vel_norm + epsilon)

        target_dir = goal_b * 2 + vel_b_norm
        target_dir_norm = torch.linalg.norm(target_dir, dim=1, keepdim=True)
        target_dir_unit = target_dir / (target_dir_norm + epsilon)  # [B * traj_num, 3]

        waypoints_dir = (
            endstate_pb[:, 1:, :] - endstate_pb[:, :-1, :]
        )  # [B * traj_num, wps_num - 1, 3]
        waypoint_norms = torch.linalg.norm(waypoints_dir, dim=-1, keepdim=True)
        waypoint_unit_vectors = waypoints_dir / (
            waypoint_norms + epsilon
        )  # [B * traj_num, wps_num - 1, 3]

        expanded_target_dir = target_dir_unit.unsqueeze(1).expand(
            -1, waypoint_unit_vectors.shape[1], -1
        )  # [B * traj_num, wps_num - 1, 3]
        cos_sim = torch.sum(
            expanded_target_dir * waypoint_unit_vectors, dim=-1
        )  # [B * traj_num, wps_num - 1]
        direction_loss_per_waypoint = 1.0 - cos_sim

        cost_dir = torch.sum(
            direction_loss_per_waypoint, dim=-1, keepdim=True
        )  # [B * traj_num, 1]

        aver_length = (
            torch.tensor(
                [self.config.length_dis[-1] * 2 / self.waypoints_num],
                dtype=length.dtype,
                device=length.device,
            )
            .unsqueeze(1)
            .repeat(1, self.waypoints_num)
        )
        multi = (
            torch.arange(
                1, self.waypoints_num + 1, dtype=length.dtype, device=length.device
            )
            .to(aver_length)
            .unsqueeze(0)
            .repeat(self.batch_size, 1)
        )

        target_length = multi * aver_length
        cost_len = torch.sum(
            torch.pow(length[:, :] - target_length, exponent=2), dim=-1, keepdim=True
        )
        # print("smooth: ", cost_dir.shape, cost_len.shape)
        return cost_dir, cost_len

    def get_goal_cost(self, end_state: torch.Tensor, goal_w: torch.Tensor):
        # end_state: [batch_size, 3]
        # goal_w: [batch_size, 3]
        cost_goal_f = torch.sum((end_state - goal_w) ** 2, dim=-1, keepdim=True)
        return cost_goal_f  # [batch_size, 1]

    def get_collision_cost(
        self, coeff: torch.Tensor, time: torch.Tensor, map_id: torch.Tensor
    ):
        # coeff: [batch_size, waypoints_num, P+1, xyz]
        B, M, P1, D = coeff.shape
        # coeff = coeff.transpose(-1, -2)  # [batch_size, waypoints_num, xyz, (P+1)]
        # coeff = coeff.flatten(1)  # [batch_size, waypoints_num * xyz * (P+1)]
        coeff = (
            coeff.permute(0, 1, 3, 2).contiguous().view(B, M * 3 * P1)  # [B,M,3,P+1]
        )
        # print(coeff.dtype)
        cost_collide = self.env_grad_layer(coeff, time, map_id, self.env_grad_wrapper)
        return cost_collide  # [batch_size, 1]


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
    uav_param = utils.UAVParam(all_args)
    model = Aeroseek(all_args)
    dataset = Aeroseek_Dataset(all_args)
    x = torch.randn(2, 1, 96, 160)
    obs = torch.randn(2, 9)
    y = model(x, obs)
    endstate_p, length = model.pred_to_endstate(y, uav_param)
    startstate_p = torch.zeros_like(endstate_p[:, :1, :])
    endstate_p = torch.cat((startstate_p, endstate_p), dim=1)
    print(endstate_p)
    # T_seg = allocate_time_batch(endstate_p, 6*2, 4*2)
    # print(T_seg)
    # exit(0)

    # length_offset = torch.arange(1, 5) * 2
    # print(length_offset)
    # hfov = 90
    # vfov = 60
    # deta = 8
    # start_yaw = 15 - deta
    # yaw = torch.zeros(length_offset.shape[0]).fill_(deta).cumsum(dim=0)+ start_yaw
    # yaw = torch.deg2rad(yaw)
    # x = length_offset * torch.cos(yaw)
    # y = length_offset * torch.sin(yaw)
    # z = torch.zeros_like(x)
    # pos = torch.stack((x,y,z),dim=-1).unsqueeze(0).repeat(2, 1, 1)
    # pos[0, 2, -1] = 1
    # print(pos.shape)
    # exit(0)

    # B = 2
    # M = 4
    # waypoints = torch.tensor(
    #     [
    #         [[0.0, 0.0, 0.0], [2, 0.2, 1.2], [4, 0.5, 0.8], [6, 0, 1]],
    #         [[0.0, 0.0, 0.0], [0.4, 0.1, 0.05], [0.8, 0.2, 0.1], [2.0, 1.8, 0.4]],
    #     ],
    #     requires_grad=True,
    # )
    waypoints = endstate_p
    T_seg = allocate_time_batch(waypoints, 6, 4)
    print(T_seg)
    print(T_seg.shape)
    vel, acc = dataset._get_random_state()
    print(vel, acc)
    # T_seg = torch.tensor([[0.1, 0.1, 0.6], [0.5, 0.6, 0.6]], requires_grad=True)
    start = {
        "vel": torch.tensor([[vel[0], vel[1], vel[2]], [0, 0, 0]]),
        "acc": torch.tensor([[acc[0], acc[1], acc[2]], [0, 0, 0]]),
    }
    goal = {
        "vel": torch.tensor([[0, 0, 0], [0, 0, 0]]),
        "acc": torch.tensor([[0, 0, 0], [0, 0, 0]]),
    }
    coeffs = minsnap_3d_cvx(waypoints, T_seg, P=7, nth=4, C=2, start=start, goal=goal)

    print(coeffs.shape)
    traj_eva = TrajectoryEvaluator(coeffs[0], T_seg[0])
    time_ = torch.linspace(0, T_seg.sum(-1)[0], 100)
    ans = traj_eva.evaluate(time_, 0)
    ans = ans.clone().detach().numpy()

    waypoint = waypoints[0].clone().detach().numpy()
    poly_x = utils.Poly5Solver(
        waypoint[0, 0], vel[0], acc[0], waypoint[-1, 0], 0, 0, time_[-1]
    )
    poly_y = utils.Poly5Solver(
        waypoint[0, 1], vel[1], acc[1], waypoint[-1, 1], 0, 0, time_[-1]
    )
    poly_z = utils.Poly5Solver(
        waypoint[0, 2], vel[2], acc[2], waypoint[-1, 2], 0, 0, time_[-1]
    )
    positions = []
    for t in time_:
        x = poly_x.get_position(t)
        y = poly_y.get_position(t)
        z = poly_z.get_position(t)
        pos = [x, y, z]
        positions.append(pos)
    positions = np.array(positions)

    # in_pos1 = positions[33, :]
    # in_pos2 = positions[66, :]
    # endstate_p[0, 1, :] = torch.from_numpy(in_pos1)
    # endstate_p[0, 2, :] = torch.from_numpy(in_pos2)
    # waypoints = endstate_p
    # T_seg = allocate_time_batch(endstate_p, 6*2, 4*2)
    # coeffs = minsnap_3d_cvx(waypoints, T_seg, P=7, nth=4, C=2, start=start, goal=goal)
    # traj_eva = TrajectoryEvaluator(coeffs[0], T_seg[0])
    # time_ = torch.linspace(0, T_seg.sum(-1)[0], 100)
    # ans = traj_eva.evaluate(time_, 0)
    # ans = ans.clone().detach().numpy()
    # waypoint = waypoints[0].clone().detach().numpy()

    print(waypoints[:, -1, :])

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(waypoint[:, 0], waypoint[:, 1], waypoint[:, 2], c="red", marker="*")
    ax.plot(ans[:, 0], ans[:, 1], ans[:, 2], label="poly7")
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], label="poly5")
    ax.legend()
    ax.set_xlabel("X-axis")
    ax.set_ylabel("Y-axis")
    ax.set_zlabel("Z-axis")
    plt.show()

    # config = utils.load_config_with_ruamel("src/Policy/Aeroseek/config/nw_config.yaml")
    # optimizer = TrajOptimizer(config)

    # start_point = torch.tensor([[0, 0, 0]], requires_grad=False)
    # end_point = torch.randn(4, 3, requires_grad=True)
    # waypoints = torch.concat((start_point, end_point), dim=0).unsqueeze(0)
    # constraints = torch.zeros(1, 2, 6)
    # T_seg = torch.tensor([[0.6, 0.6, 0.8, 0.3]], requires_grad=True)
    # map_id = torch.tensor([0])
    # target_position = torch.ones(1, 3)
    # print(waypoints)
    # optimizer.optimize_trajectory(
    #     waypoints, constraints, T_seg, map_id, None, target_position
    # )
    # print(end_point.grad)
    # print(T_seg.grad)
    pass
