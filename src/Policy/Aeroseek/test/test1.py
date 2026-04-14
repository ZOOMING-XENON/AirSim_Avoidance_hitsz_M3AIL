import torch
import torch.nn.functional as F
import cvxpy as cp
from cvxpylayers.torch import CvxpyLayer

from Aeroseek.model.utils import utils
from Aeroseek.model.nw_traj_generator import TrajectoryEvaluator


# =========================
#  百分比 -> 段时长 可导映射
# =========================

def time_from_percent_softmax(logits: torch.Tensor, T_total: torch.Tensor):
    p = F.softmax(logits, dim=-1)
    T_seg = p * T_total
    return T_seg, p


def time_from_percent_softmax_min(logits: torch.Tensor, T_total: torch.Tensor, T_min: float = 0.05):
    M = logits.size(-1)
    remain = T_total - M * T_min
    remain = torch.clamp(remain, min=1e-8)
    p = F.softmax(logits, dim=-1)
    T_seg = T_min + remain * p
    return T_seg, p


def time_from_percent_softplus(u: torch.Tensor, T_total: torch.Tensor, eps: float = 1e-3):
    a = F.softplus(u) + eps
    p = a / a.sum(dim=-1, keepdim=True)
    T_seg = p * T_total
    return T_seg, p


# =========================
#  多项式基底 & Q 块 & 块对角
# =========================

def poly_basis_row(order: int, tau: torch.Tensor, T: torch.Tensor, P: int = 7):
    k = torch.arange(P + 1, dtype=tau.dtype, device=tau.device)
    coeff = torch.ones_like(k)
    for r in range(order):
        coeff = coeff * torch.clamp(k - r, min=0)
    p = torch.clamp(k - order, min=0)
    basis = coeff * (tau ** p)
    if order > 0:
        basis = basis / (T ** order)
    return basis


def Q_block(T: torch.Tensor, P: int = 7, nth: int = 4):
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
        base
    )
    base = base / (T ** (2 * nth - 1))
    base = 0.5 * (base + base.T) + 1e-9 * torch.eye(P + 1, device=T.device)
    return base


def block_diag(blocks: torch.Tensor) -> torch.Tensor:
    M, n, _ = blocks.shape
    out = blocks.new_zeros(M * n, M * n)
    for s in range(M):
        out[s * n:(s + 1) * n, s * n:(s + 1) * n] = blocks[s]
    return out


# =========================
# 约束构造 (1D)
# =========================

def build_Ad_1d(waypoints: torch.Tensor, T: torch.Tensor, P=7, C=3, start=None, goal=None):
    rows, vals = [], []
    M = T.numel()
    nvar = (P + 1) * M

    def add(seg, tau, order, value):
        row = torch.zeros(nvar, dtype=T.dtype, device=T.device)
        i0 = seg * (P + 1)
        i1 = (seg + 1) * (P + 1)
        row[i0:i1] = poly_basis_row(
            order,
            torch.as_tensor(tau, dtype=T.dtype, device=T.device),
            T[seg],
            P
        )
        rows.append(row)
        vals.append(torch.as_tensor(value, dtype=T.dtype, device=T.device))

    # 起点和终点
    add(0, 0.0, 0, waypoints[0])
    add(M - 1, 1.0, 0, waypoints[-1])

    # 中间路点
    for s in range(M - 1):
        add(s, 1.0, 0, waypoints[s + 1])
        add(s + 1, 0.0, 0, waypoints[s + 1])

    # 起点/终点的导数
    if start:
        if 'vel' in start: add(0, 0.0, 1, start['vel'])
        if 'acc' in start: add(0, 0.0, 2, start['acc'])
    if goal:
        if 'vel' in goal: add(M - 1, 1.0, 1, goal['vel'])
        if 'acc' in goal: add(M - 1, 1.0, 2, goal['acc'])

    # 段间连续性
    for s in range(M - 1):
        for r in range(1, C + 1):
            row = torch.zeros(nvar, dtype=T.dtype, device=T.device)
            i0 = s * (P + 1)
            i1 = (s + 1) * (P + 1)
            j0 = (s + 1) * (P + 1)
            j1 = (s + 2) * (P + 1)
            row[i0:i1] = poly_basis_row(r, torch.tensor(1.0, dtype=T.dtype, device=T.device), T[s], P)
            row[j0:j1] = -poly_basis_row(r, torch.tensor(0.0, dtype=T.dtype, device=T.device), T[s + 1], P)
            rows.append(row)
            vals.append(torch.tensor(0.0, dtype=T.dtype, device=T.device))

    A = torch.stack(rows, dim=0)
    d = torch.stack(vals, dim=0)
    return A, d


# =========================
# QP layer 构造
# =========================

def build_layer_qp(nvar, ncon):
    b = cp.Variable(nvar)
    Lp = cp.Parameter((nvar, nvar), name="L")
    Ap = cp.Parameter((ncon, nvar), name="A")
    dp = cp.Parameter(ncon, name="d")

    obj = 0.5 * cp.sum_squares(Lp @ b)   # 等价于 0.5 * b^T Q b
    cons = [Ap @ b == dp]

    prob = cp.Problem(cp.Minimize(obj), cons)
    assert prob.is_dpp()
    return CvxpyLayer(prob, parameters=[Lp, Ap, dp], variables=[b])


# 全局缓存，避免重复 build
_LAYER_CACHE = {}


# =========================
# Min-Snap 1D
# =========================

def minsnap_1d_cvx(waypoints, T, P=7, nth=4, C=3, start=None, goal=None):
    M = T.numel()

    # Q
    blocks = torch.stack([Q_block(T[s], P, nth) for s in range(M)], dim=0)
    Q = block_diag(blocks)
    Q = 0.5 * (Q + Q.T) + 1e-6 * torch.eye(Q.shape[0], dtype=Q.dtype, device=Q.device)
    L = torch.linalg.cholesky(Q)

    # A, d
    A, d = build_Ad_1d(waypoints, T, P, C, start, goal)

    nvar, ncon = Q.shape[0], A.shape[0]
    key = (nvar, ncon)
    print(key)

    if key not in _LAYER_CACHE:
        _LAYER_CACHE[key] = build_layer_qp(nvar, ncon)
    layer = _LAYER_CACHE[key]

    # 保证 double 类型，waypoints 的梯度能传到 d
    Lp = L.to(torch.float64)
    Ap = A.to(torch.float64)
    dp = d.to(torch.float64)

    (b_star,) = layer(Lp, Ap, dp)
    return b_star.reshape(M, P + 1)


# =========================
# Min-Snap 3D
# =========================

def minsnap_3d_cvx(waypoints_xyz, T, P=7, nth=4, C=3, start=None, goal=None):
    coeffs = []
    for axis in range(3):
        st, gl = {}, {}
        if start:
            if 'vel' in start: st['vel'] = start['vel'][axis]
            if 'acc' in start: st['acc'] = start['acc'][axis]
        if goal:
            if 'vel' in goal: gl['vel'] = goal['vel'][axis]
            if 'acc' in goal: gl['acc'] = goal['acc'][axis]

        b = minsnap_1d_cvx(waypoints_xyz[:, axis], T, P, nth, C, st, gl)
        coeffs.append(b)

    return torch.stack(coeffs, dim=-1)  # (M, P+1, 3)


# =========================
# Demo
# =========================

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

def _demo():
    torch.set_default_dtype(torch.float64)

    M = 3
    waypoints = torch.tensor([
        [0., 0., 0.],
        [1., 0.5, 0.2],
        [1.5, 1., 0.3],
        [2., 1.8, 0.4]
    ], requires_grad=True)

    T_seg = torch.tensor([0.6, 0.6, 0.8], requires_grad=True)

    start = {'vel': torch.tensor([0., 0., 0.]), 'acc': torch.tensor([0., 0., 0.])}
    goal  = {'vel': torch.tensor([0., 0., 0.]), 'acc': torch.tensor([0., 0., 0.])}

    coeffs = minsnap_3d_cvx(waypoints, T_seg, P=7, nth=4, C=3, start=start, goal=goal)
    traj = TrajectoryEvaluator(coeffs, T_seg)

    ans = traj.evaluate(torch.linspace(0, 2, 100), 0).detach().numpy()
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')

    # 绘制三维线
    ax.plot(ans[:,0], ans[:,1], ans[:,2], color='b', linewidth=2)

    # 设置坐标轴标签
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    plt.show()


if __name__ == "__main__":
    _demo()
