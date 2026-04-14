import sympy as sp


def print_rotation_expressions():
    """
    打印绕 X (pitch), Y (roll), Z (yaw) 轴旋转的表达式，并输出最终旋转后的向量表示
    """
    # 定义符号变量
    roll, pitch, yaw = sp.symbols("roll pitch yaw")  # 欧拉角（弧度）
    x, y, z = sp.symbols("x y z")  # 原始向量

    # 绕 X 轴的旋转矩阵
    Rx = sp.Matrix(
        [
            [1, 0, 0],
            [0, sp.cos(roll), -sp.sin(roll)],
            [0, sp.sin(roll), sp.cos(roll)],
        ]
    )
    print("绕 X 轴 (roll) 旋转的矩阵 Rx:")
    sp.pprint(Rx, use_unicode=True)
    print()

    # 绕 Y 轴的旋转矩阵
    Ry = sp.Matrix(
        [[sp.cos(pitch), 0, sp.sin(pitch)], [0, 1, 0], [-sp.sin(pitch), 0, sp.cos(pitch)]]
    )
    print("绕 Y 轴 (pitch) 旋转的矩阵 Ry:")
    sp.pprint(Ry, use_unicode=True)
    print()

    # 绕 Z 轴的旋转矩阵
    Rz = sp.Matrix(
        [[sp.cos(yaw), -sp.sin(yaw), 0], [sp.sin(yaw), sp.cos(yaw), 0], [0, 0, 1]]
    )
    print("绕 Z 轴 (yaw) 旋转的矩阵 Rz:")
    sp.pprint(Rz, use_unicode=True)
    print()

    # 组合旋转矩阵
    R = Rz * Ry * Rx
    sp.pprint(R, use_unicode=True)
    print()

    # 原始向量
    vector = sp.Matrix([x, y, z])

    # 计算旋转后的向量
    rotated_vector = R * vector
    print("旋转后的向量表达式:")
    sp.pprint(rotated_vector, use_unicode=True)
    print()


# 调用方法打印表达式
print_rotation_expressions()
