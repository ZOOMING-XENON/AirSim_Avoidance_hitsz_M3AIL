import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def fit_7th_order_polynomial(start_state, end_state, middle_states, T_total):
    """
    使用7次多项式拟合轨迹。

    参数:
    start_state (list): 起点状态 [位置, 速度, 加速度]
    end_state (list): 终点状态 [位置, 速度, 加速度]
    middle_states (list of lists): 中间点状态 [[时间, 位置, 速度], ...]
    T_total (float): 总时间

    返回:
    numpy.poly1d: 拟合好的多项式对象。
    """
    
    # 验证输入
    if len(start_state) != 3 or len(end_state) != 3:
        raise ValueError("起始和终点状态必须包含位置、速度和加速度。")

    num_constraints = 6 + len(middle_states) * 2
    if num_constraints > 8:
        raise ValueError("约束条件过多，无法用7次多项式拟合。")
    if num_constraints < 8:
        raise ValueError("约束条件过少，无法唯一确定7次多项式。")
    
    # 建立线性方程组 Ax = b
    A = np.zeros((8, 8))
    b = np.zeros(8)
    
    # 定义多项式和其导数
    def p(t, n):
        return t**n
    
    def p_prime(t, n):
        return n * t**(n-1) if n > 0 else 0
        
    def p_double_prime(t, n):
        return n * (n-1) * t**(n-2) if n > 1 else 0

    row_idx = 0
    
    # 1. 起点约束 (t=0)
    # 位置
    for i in range(8):
        A[row_idx, i] = p(0, i)
    b[row_idx] = start_state[0]
    row_idx += 1
    
    # 速度
    for i in range(8):
        A[row_idx, i] = p_prime(0, i)
    b[row_idx] = start_state[1]
    row_idx += 1
    
    # 加速度
    for i in range(8):
        A[row_idx, i] = p_double_prime(0, i)
    b[row_idx] = start_state[2]
    row_idx += 1
    
    # 2. 终点约束 (t=T_total)
    # 位置
    for i in range(8):
        A[row_idx, i] = p(T_total, i)
    b[row_idx] = end_state[0]
    row_idx += 1
    
    # 速度
    for i in range(8):
        A[row_idx, i] = p_prime(T_total, i)
    b[row_idx] = end_state[1]
    row_idx += 1
    
    # 加速度
    for i in range(8):
        A[row_idx, i] = p_double_prime(T_total, i)
    b[row_idx] = end_state[2]
    row_idx += 1
    
    # 3. 中间点约束
    for state in middle_states:
        t_middle, pos_middle, vel_middle = state
        
        # 位置约束
        for i in range(8):
            A[row_idx, i] = p(t_middle, i)
        b[row_idx] = pos_middle
        row_idx += 1
        
        # 速度约束
        for i in range(8):
            A[row_idx, i] = p_prime(t_middle, i)
        b[row_idx] = vel_middle
        row_idx += 1

    # 求解线性方程组 Ax = b
    try:
        coeffs = np.linalg.solve(A, b)
        # 反转系数，以符合 numpy.poly1d 的惯例 (高次在前)
        coeffs = coeffs[::-1]
    except np.linalg.LinAlgError:
        print("警告: 矩阵为奇异矩阵。约束条件可能存在冲突或线性相关。")
        return None
        
    # 返回一个多项式对象
    return np.poly1d(coeffs)

# --- 示例用法 ---
if __name__ == "__main__":
    # 定义轨迹约束
    start_state = [0.0, 0.0, 0.0]  # 起点 [位置, 速度, 加速度]
    end_state = [10.0, 0.0, 0.0]    # 终点 [位置, 速度, 加速度]
    T_total = 5.0                   # 总时间
    
    # 中间点约束
    middle_states = [
        [2.0, 3.0, 2.0],  # 中间点：[时间, 位置, 速度]
    ]

    # 拟合多项式
    poly = fit_7th_order_polynomial(start_state, end_state, middle_states, T_total)

    if poly is not None:
        print("拟合的多项式系数 (从高次到低次):")
        print(poly.coeffs)
        
        # 绘图验证
        t_values = np.linspace(0, T_total, 100)
        
        position = poly(t_values)
        velocity = np.polyder(poly, 1)(t_values)
        acceleration = np.polyder(poly, 2)(t_values)
        
        fig, axs = plt.subplots(3, 1, figsize=(10, 12))
        
        # 位置图
        axs[0].plot(t_values, position, label='位置')
        axs[0].plot(0, start_state[0], 'ro', label='起点')
        axs[0].plot(T_total, end_state[0], 'bo', label='终点')
        for t, pos, _ in middle_states:
            axs[0].plot(t, pos, 'go', label='中间点' if t == middle_states[0][0] else None)
        axs[0].set_title('位置随时间变化')
        axs[0].set_xlabel('时间 (s)')
        axs[0].set_ylabel('位置')
        axs[0].legend()
        axs[0].grid(True)
        
        # 速度图
        axs[1].plot(t_values, velocity, label='速度')
        axs[1].plot(0, start_state[1], 'ro', label='起点')
        axs[1].plot(T_total, end_state[1], 'bo', label='终点')
        for t, _, vel in middle_states:
            axs[1].plot(t, vel, 'go', label='中间点' if t == middle_states[0][0] else None)
        axs[1].set_title('速度随时间变化')
        axs[1].set_xlabel('时间 (s)')
        axs[1].set_ylabel('速度')
        axs[1].legend()
        axs[1].grid(True)
        
        # 加速度图
        axs[2].plot(t_values, acceleration, label='加速度')
        axs[2].plot(0, start_state[2], 'ro', label='起点')
        axs[2].plot(T_total, end_state[2], 'bo', label='终点')
        axs[2].set_title('加速度随时间变化')
        axs[2].set_xlabel('时间 (s)')
        axs[2].set_ylabel('加速度')
        axs[2].legend()
        axs[2].grid(True)
        
        plt.tight_layout()
        plt.show()