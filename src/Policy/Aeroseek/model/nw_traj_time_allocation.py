import torch
import torch.nn.functional as F
import cvxpy as cp
from cvxpylayers.torch import CvxpyLayer

# =========================
#  Percent -> durations (稳健版本)
# =========================
def time_from_percent_softmax_min(
    logits: torch.Tensor,
    T_total: torch.Tensor,
    T_min: float = 0.10,        # 稍大一点更稳
    eps_mix: float = 1e-3       # 混入均匀比例，避免极端 p
):
    """
    logits: [M], unconstrained
    T_total: scalar tensor (), or [1]
    return: T_seg [M], p [M]
    """
    if T_total.ndim > 0:
        T_total = T_total.squeeze()
    M = logits.numel()
    remain = (T_total - M * T_min).clamp_min(1e-8)
    p = F.softmax(logits, dim=-1)
    if eps_mix > 0:
        p = (1.0 - eps_mix) * p + eps_mix / M
    T_seg = T_min + remain * p
    return T_seg, p


# =========================
#  Polynomial basis & Q
# =========================
def poly_basis_row(order: int, tau: torch.Tensor, T: torch.Tensor, P: int = 7):
    # tau, T are scalar tensors (float64)
    k = torch.arange(P + 1, dtype=tau.dtype, device=tau.device)
    coeff = torch.ones_like(k)
    for r in range(order):
        coeff = coeff * torch.clamp(k - r, min=0)
    p = torch.clamp(k - order, min=0)
    basis = coeff * (tau ** p)
    if order > 0:
        basis = basis / (T ** order)
    return basis  # [P+1]

def Q_block(T: torch.Tensor, P: int = 7, nth: int = 4):
    # T: scalar tensor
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
    base = base / (T ** (2 * nth - 1))
    base = 0.5 * (base + base.T) + 1e-9 * torch.eye(P + 1, device=T.device, dtype=T.dtype)
    return base

def block_diag(blocks: torch.Tensor) -> torch.Tensor:
    # blocks: (M, P+1, P+1)
    M, n, _ = blocks.shape
    out = blocks.new_zeros(M * n, M * n)
    for s in range(M):
        out[s*n:(s+1)*n, s*n:(s+1)*n] = blocks[s]
    return out


# =========================
#  Equality constraints A b = d  (1D)
# =========================
def build_Ad_1d(waypoints: torch.Tensor, T: torch.Tensor, P=7, C=3, start=None, goal=None):
    """
    waypoints: [M+1] (1D along one axis), float64
    T:        [M]    (segment times), float64
    """
    rows, vals = [], []
    M = T.numel()
    nvar = (P + 1) * M

    def add(seg, tau, order, value):
        row = torch.zeros(nvar, dtype=T.dtype, device=T.device)
        i0 = seg*(P+1); i1 = (seg+1)*(P+1)
        row[i0:i1] = poly_basis_row(order, torch.as_tensor(tau, dtype=T.dtype, device=T.device), T[seg], P)
        rows.append(row)
        vals.append(torch.as_tensor(value, dtype=T.dtype, device=T.device))

    # positions at endpoints
    add(0,   0.0, 0, waypoints[0])
    add(M-1, 1.0, 0, waypoints[-1])

    # interior waypoints (C^0)
    for s in range(M-1):
        add(s,   1.0, 0, waypoints[s+1])
        add(s+1, 0.0, 0, waypoints[s+1])

    # boundary derivatives
    if start:
        if 'vel' in start: add(0,   0.0, 1, start['vel'])
        if 'acc' in start: add(0,   0.0, 2, start['acc'])
    if goal:
        if 'vel' in goal:  add(M-1, 1.0, 1, goal['vel'])
        if 'acc' in goal:  add(M-1, 1.0, 2, goal['acc'])

    # continuity up to C (1..C)
    for s in range(M-1):
        for r in range(1, C+1):
            row = torch.zeros(nvar, dtype=T.dtype, device=T.device)
            i0 = s*(P+1);   i1 = (s+1)*(P+1)
            j0 = (s+1)*(P+1); j1 = (s+2)*(P+1)
            row[i0:i1] =  poly_basis_row(r, torch.tensor(1.0, dtype=T.dtype, device=T.device), T[s],   P)
            row[j0:j1] = -poly_basis_row(r, torch.tensor(0.0, dtype=T.dtype, device=T.device), T[s+1], P)
            rows.append(row); vals.append(torch.tensor(0.0, dtype=T.dtype, device=T.device))

    A = torch.stack(rows, dim=0)  # [ncon, nvar]
    d = torch.stack(vals, dim=0)  # [ncon]
    return A, d


# =========================
#  QP layers: 硬等式 + 软等式
# =========================
_LAYER_CACHE = {}

def build_layer_qp_hard(nvar, ncon):
    b  = cp.Variable(nvar)
    Lp = cp.Parameter((nvar, nvar), name="L")
    Ap = cp.Parameter((ncon, nvar), name="A")
    dp = cp.Parameter(ncon, name="d")
    obj  = 0.5 * cp.sum_squares(Lp @ b)
    cons = [Ap @ b == dp]
    prob = cp.Problem(cp.Minimize(obj), cons)
    assert prob.is_dpp()
    return CvxpyLayer(
        prob, parameters=[Lp, Ap, dp], variables=[b],
        solver_args={"eps": 1e-6, "max_iters": 20000, "acceleration_lookback": 50, "normalize": True}
    )

def build_layer_qp_soft(nvar, ncon, rho=1e3):
    b  = cp.Variable(nvar)
    Lp = cp.Parameter((nvar, nvar), name="L")
    Ap = cp.Parameter((ncon, nvar), name="A")
    dp = cp.Parameter(ncon, name="d")
    obj  = 0.5 * cp.sum_squares(Lp @ b) + 0.5 * rho * cp.sum_squares(Ap @ b - dp)
    prob = cp.Problem(cp.Minimize(obj))
    assert prob.is_dpp()
    return CvxpyLayer(
        prob, parameters=[Lp, Ap, dp], variables=[b],
        solver_args={"eps": 1e-6, "max_iters": 20000, "acceleration_lookback": 50, "normalize": True}
    )


# =========================
#  Min-snap cost for a 3D trajectory (given T) —— 安全求解
# =========================
def minsnap_cost_3d(waypoints_xyz: torch.Tensor,
                    T: torch.Tensor,
                    P=7, nth=4, C=3,
                    start=None, goal=None):
    """
    waypoints_xyz: [M+1, 3], float64
    T: [M], float64
    return: scalar cost
    """
    M = T.numel()
    # Q & Cholesky
    blocks = torch.stack([Q_block(T[s], P, nth) for s in range(M)], dim=0)  # [M, P+1, P+1]
    Q = block_diag(blocks)                                                  # [M*(P+1), M*(P+1)]
    Q = 0.5*(Q+Q.T) + 1e-9*torch.eye(Q.shape[0], dtype=Q.dtype, device=Q.device)
    L = torch.linalg.cholesky(Q)

    nvar = Q.shape[0]
    total_cost = torch.zeros((), dtype=T.dtype, device=T.device)

    for axis in range(3):
        st, gl = {}, {}
        if start:
            if 'vel' in start: st['vel'] = start['vel'][axis]
            if 'acc' in start: st['acc'] = start['acc'][axis]
        if goal:
            if 'vel' in goal: gl['vel'] = goal['vel'][axis]
            if 'acc' in goal: gl['acc'] = goal['acc'][axis]

        A, d = build_Ad_1d(waypoints_xyz[:, axis], T, P, C, st, gl)
        ncon = A.shape[0]

        key_h = (int(nvar), int(ncon), 'hard')
        key_s = (int(nvar), int(ncon), 'soft')
        if key_h not in _LAYER_CACHE:
            _LAYER_CACHE[key_h] = build_layer_qp_hard(nvar, ncon)
        if key_s not in _LAYER_CACHE:
            _LAYER_CACHE[key_s] = build_layer_qp_soft(nvar, ncon, rho=1e3)

        Lp = L.to(torch.float64); Ap = A.to(torch.float64); dp = d.to(torch.float64)

        try:
            (b_star,) = _LAYER_CACHE[key_h](Lp, Ap, dp)
        except Exception:
            (b_star,) = _LAYER_CACHE[key_s](Lp, Ap, dp)

        total_cost = total_cost + 0.5 * (Lp @ b_star).pow(2).sum()

    return total_cost


# =========================
#  Gradient Descent + Backtracking line search on logits
# =========================
@torch.no_grad()
def armijo_backtracking(u, g, f_val, dir_vec, f_eval, c=1e-4, alpha0=0.5, beta=0.5, max_ls=25):
    """
    u: current logits [M]
    g: grad wrt u [M]
    f_val: scalar
    dir_vec: usually -g
    f_eval: callable(u_new)-> scalar
    """
    step = alpha0
    g_dot_d = (g * dir_vec).sum().item()
    for _ in range(max_ls):
        u_new = u + step * dir_vec
        f_new = f_eval(u_new)
        if f_new <= f_val + c * step * g_dot_d:
            return u_new, step, f_new
        step *= beta
    return u, 0.0, f_val


def optimize_time_allocation_Tstar(waypoints_xyz: torch.Tensor,
                                   T_total: float,
                                   start=None, goal=None,
                                   P=7, nth=4, C=3,
                                   T_min=0.10,
                                   max_iter=80,
                                   alpha0=0.5, beta=0.5, c=1e-4,
                                   g_tol=1e-6,
                                   verbose=True):
    """
    输入：
      waypoints_xyz: [M+1,3], float64
      T_total: float
      start/goal: dict with 'vel'/'acc' 1x3 tensors (float64) 或 None
    输出：
      T_star: [M] float64
    """
    device = waypoints_xyz.device
    dtype  = torch.float64
    waypoints_xyz = waypoints_xyz.to(dtype)

    M = waypoints_xyz.shape[0] - 1

    # —— 初始化 logits：按段长比例更稳 —— #
    seg = waypoints_xyz[1:] - waypoints_xyz[:-1]            # [M,3]
    seg_len = seg.norm(dim=-1)
    if float(seg_len.sum()) > 0:
        p0 = (seg_len / seg_len.sum()).clamp_min(1e-6)
        u = p0.log().detach().clone().requires_grad_(True)
    else:
        u = torch.zeros(M, dtype=dtype, device=device, requires_grad=True)

    def loss_from_logits(u_vec: torch.Tensor):
        T_seg, _ = time_from_percent_softmax_min(
            u_vec, torch.tensor(T_total, dtype=dtype, device=device),
            T_min=T_min, eps_mix=1e-3
        )
        return minsnap_cost_3d(waypoints_xyz, T_seg, P, nth, C, start, goal)

    for it in range(1, max_iter+1):
        T_seg, _ = time_from_percent_softmax_min(
            u, torch.tensor(T_total, dtype=dtype, device=device),
            T_min=T_min, eps_mix=1e-3
        )
        cost = minsnap_cost_3d(waypoints_xyz, T_seg, P, nth, C, start, goal)
        (grad_u,) = torch.autograd.grad(cost, u, retain_graph=False, create_graph=False)
        g_norm = grad_u.norm().item()

        if verbose:
            print(f"[Iter {it:02d}] cost={cost.item():.6e} | ||grad||={g_norm:.3e}")

        if g_norm < g_tol:
            break

        def f_eval(u_new: torch.Tensor):
            try:
                return loss_from_logits(u_new).item()
            except Exception:
                return float("inf")  # 触发回溯继续缩步

        u_old = u.detach()
        u_next, step, f_next = armijo_backtracking(
            u_old, grad_u.detach(), cost.item(),
            dir_vec=(-grad_u.detach()),
            f_eval=f_eval, c=c, alpha0=alpha0, beta=beta, max_ls=25
        )
        u = u_next.detach().requires_grad_(True)

    T_star, _ = time_from_percent_softmax_min(
        u.detach(), torch.tensor(T_total, dtype=dtype, device=device),
        T_min=T_min, eps_mix=1e-3
    )
    return T_star  # [M], float64


# =========================
#  Demo
# =========================
if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    waypoints = torch.tensor([
        [0.,0.,0.],
        [1.,0.5,0.2],
        [1.5,1.,0.3],
        [2.,1.8,0.4],
    ], device=device, dtype=torch.float64)

    start = {'vel': torch.tensor([0.,0.,0.], device=device, dtype=torch.float64),
             'acc': torch.tensor([0.,2.,0.], device=device, dtype=torch.float64)}
    goal  = {'vel': torch.tensor([11.,0.,0.], device=device, dtype=torch.float64),
             'acc': torch.tensor([2.,0.,0.],  device=device, dtype=torch.float64)}

    T_total = 2.0

    T_star = optimize_time_allocation_Tstar(
        waypoints_xyz=waypoints,
        T_total=T_total,
        start=start, goal=goal,
        P=7, nth=4, C=3,
        T_min=0.10,                  # 稍大一点
        max_iter=80, alpha0=0.5, beta=0.5, c=1e-4,
        g_tol=1e-6, verbose=True
    )

    print("T* =", T_star.cpu().numpy(), " sum=", float(T_star.sum()))
