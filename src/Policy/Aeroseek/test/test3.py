import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

from Aeroseek.model.utils.utils import Poly5Solver

class Poly7Solver:
    def __init__(self, p0, v0, a0, j0, pf, vf, af, jf, Tf):
        """
        Solver for a 7th-order polynomial trajectory with 8 constraints:
        - Start state at t=0: p0, v0, a0, j0
        - Final state at t=Tf: pf, vf, af, jf
        """
        self.total_time = Tf

        # State vector S
        S = np.array([p0, v0, a0, j0, pf, vf, af, jf])

        # Construct mapping matrix M (8x8)
        M = np.zeros((8, 8))

        # t = 0 (Start conditions)
        M[0, :] = [1, 0, 0, 0, 0, 0, 0, 0]            # p(0)
        M[1, :] = [0, 1, 0, 0, 0, 0, 0, 0]            # v(0)
        M[2, :] = [0, 0, 2, 0, 0, 0, 0, 0]            # a(0)
        M[3, :] = [0, 0, 0, 6, 0, 0, 0, 0]            # j(0)

        # t = Tf (Final conditions)
        T = Tf
        M[4, :] = [T**i for i in range(8)]                         # p(T)
        M[5, :] = [i*T**(i-1) if i >= 1 else 0 for i in range(8)]  # v(T)
        M[6, :] = [i*(i-1)*T**(i-2) if i >= 2 else 0 for i in range(8)]  # a(T)
        M[7, :] = [i*(i-1)*(i-2)*T**(i-3) if i >= 3 else 0 for i in range(8)]  # j(T)

        # Solve for coefficients
        self.A = np.linalg.solve(M, S)

    def get_derivatives(self, t, order):
        """General function to get any derivative at time t."""
        coeffs = self.A.copy()
        for _ in range(order):
            new_coeffs = np.zeros_like(coeffs)
            for i in range(1, len(coeffs)):
                new_coeffs[i-1] = coeffs[i] * i
            coeffs = new_coeffs
        t_vec = np.array([t**i for i in range(8)])
        return np.dot(coeffs, t_vec)

    def get_position(self, t):
        return self.get_derivatives(t, 0)

    def get_velocity(self, t):
        return self.get_derivatives(t, 1)

    def get_acceleration(self, t):
        return self.get_derivatives(t, 2)

    def get_jerk(self, t):
        return self.get_derivatives(t, 3)

    def get_snap(self, t):
        return self.get_derivatives(t, 4)

    def jerk_integral(self, method="matrix", K=50):
        """
        Compute ∫ j(t)^2 dt over [0, Tf].
        method = "matrix": analytic quadratic form
        method = "numeric": numerical integration
        """
        if method == "numeric":
            def jerk_sq(t):
                return self.get_jerk(t)**2
            val, _ = quad(jerk_sq, 0, self.total_time)
            return val

        elif method == "matrix":
            Q = np.zeros((8, 8))
            T = self.total_time
            for i in range(3, 8):
                for j in range(3, 8):
                    coeff = (i*(i-1)*(i-2)) * (j*(j-1)*(j-2))
                    Q[i, j] = coeff * T**(i+j-5) / (i+j-5)
            return float(self.A @ Q @ self.A)

        else:
            raise ValueError("method must be 'matrix' or 'numeric'")
        
    def snap_integral(self, method="matrix"):
        """
        Compute ∫ (snap(t))^2 dt over [0, Tf].
        method = "matrix": analytic quadratic form
        method = "numeric": numerical integration
        """
        T = self.total_time

        if method == "numeric":
            def snap_sq(t):
                # snap(t) = 24*A4 + 120*A5*t + 360*A6*t^2 + ...
                return self.get_snap(t) ** 2
            val, _ = quad(snap_sq, 0, T)
            return val

        elif method == "matrix":
            Q = np.zeros((len(self.A), len(self.A)))
            n = len(self.A)
            for i in range(4, n):
                for j in range(4, n):
                    coeff = (i*(i-1)*(i-2)*(i-3)) * (j*(j-1)*(j-2)*(j-3))
                    Q[i, j] = coeff * T**(i+j-7) / (i+j-7)
            return float(self.A @ Q @ self.A)

        else:
            raise ValueError("method must be 'matrix' or 'numeric'")

# ==========================================================
# =================== 使用示例 ==============================
# ==========================================================
if __name__ == '__main__':
    # --- 1. 定义轨迹约束条件 ---
    # 起点状态 (t=0)
    p0, v0, a0 = 0, 0, 0
    
    # 终点状态 (t=Tf)
    pf, vf, af = 10, 0, 0
    
    # 中间点状态 (t=t_via)
    t_via = 2.0
    p_via, v_via = 6, 2
    
    # 总时间
    Tf = 5.0

    # --- 2. 求解多项式 ---
    solver_x = Poly7Solver(p0, v0, a0, 0, pf, vf, af, 0, Tf)
    solver_x2 = Poly5Solver(p0, v0, a0, pf, vf, af, Tf)

    print("jerk积分 (矩阵法):", solver_x.snap_integral(method="numeric"))
    print("jerk积分 (矩阵法):", solver_x2.snap_integral(method="matrix"))

    # --- 3. 验证结果 (已修正) ---
    print("求解出的系数 A:", np.round(solver_x.A, 2))
    print("-" * 30)
    print("验证约束条件:")
    # 使用 .item() 从数组中提取单个数值
    print(f"p(0) = {solver_x.get_position(0).item():.2f} (期望: {p0})")
    print(f"v(0) = {solver_x.get_velocity(0).item():.2f} (期望: {v0})")
    print(f"a(0) = {solver_x.get_acceleration(0).item():.2f} (期望: {a0})")
    print("-" * 30)
    print(f"p({t_via}) = {solver_x.get_position(t_via).item():.2f} (期望: {p_via})")
    print(f"v({t_via}) = {solver_x.get_velocity(t_via).item():.2f} (期望: {v_via})")
    print("-" * 30)
    print(f"p({Tf}) = {solver_x.get_position(Tf).item():.2f} (期望: {pf})")
    print(f"v({Tf}) = {solver_x.get_velocity(Tf).item():.2f} (期望: {vf})")
    print(f"a({Tf}) = {solver_x.get_acceleration(Tf).item():.2f} (期望: {af})")
    
    # --- 4. 绘制轨迹图像 (无需修改) ---
    time_steps = np.linspace(0, Tf, 200)
    
    positions = solver_x.get_position(time_steps)
    velocities = solver_x.get_velocity(time_steps)
    accelerations = solver_x.get_acceleration(time_steps)
    jerks = solver_x.get_jerk(time_steps)
    
    fig, axs = plt.subplots(4, 1, figsize=(10, 12))
    fig.suptitle('7th-Order Polynomial Trajectory', fontsize=16)

    axs[0].plot(time_steps, positions, label='Position')
    axs[0].scatter([0, t_via, Tf], [p0, p_via, pf], c='r')
    axs[0].set_ylabel('Position')
    axs[0].grid(True)
    
    axs[1].plot(time_steps, velocities, label='Velocity')
    axs[1].scatter([0, t_via, Tf], [v0, v_via, vf], c='r')
    axs[1].set_ylabel('Velocity')
    axs[1].grid(True)
    
    axs[2].plot(time_steps, accelerations, label='Acceleration')
    axs[2].scatter([0, Tf], [a0, af], c='r')
    axs[2].set_ylabel('Acceleration')
    axs[2].grid(True)
    
    axs[3].plot(time_steps, jerks, label='Jerk')
    axs[3].set_ylabel('Jerk')
    axs[3].set_xlabel('Time (s)')
    axs[3].grid(True)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()